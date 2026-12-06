"""Train a LoRA adapter on Gemma 4 for xEdge tool calling.

Reads conversations produced by data/gen_train.py, renders them with the model's chat template and trains only on
what the model itself must write: its replies and tool calls. System prompt, tool declarations, user messages and
tool results are context, not targets.

  python train/train_lora.py --data data/train.jsonl --out runs/e2b-lora            # full run
  python train/train_lora.py --data data/train.jsonl --out runs/probe --max-steps 5  # speed check

Then merge the adapter (train/merge_lora.py), score it (eval/eval_tools.py) and convert it (scripts/convert.sh).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Attention projections of the language model only; the vision and audio towers stay untouched.
TARGETS = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
MODEL_TURN = re.compile(r"<\|turn>model\n(.*?<turn\|>)", re.S)
# After a tool call the model writes the opening <|tool_response> tag and stops; the app supplies the rest.
TOOL_RESULT = re.compile(r"(?<=<\|tool_response>).*?<tool_response\|>", re.S)


def encode(tokenizer, row: dict, max_tokens: int) -> dict | None:
    """Token ids plus labels that are -100 everywhere except the text the model must produce."""
    text = tokenizer.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False)
    learn = [False] * len(text)
    for turn in MODEL_TURN.finditer(text):
        for i in range(turn.start(1), turn.end(1)):
            learn[i] = True
        for result in TOOL_RESULT.finditer(text, turn.start(1), turn.end(1)):
            for i in range(result.start(), result.end()):
                learn[i] = False
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_tokens:
        return None
    labels = [tok if end > start and learn[start] else -100 for tok, (start, end) in zip(ids, enc["offset_mapping"])]
    return {"input_ids": ids, "labels": labels}


def target_loss(model, row: dict, device: str) -> torch.Tensor:
    """Cross-entropy on the target tokens only.

    Projecting every position onto the 262k-token vocabulary costs gigabytes per conversation, and only a few dozen
    positions carry a label, so the output layer runs on those alone.
    """
    core = model.base_model.model
    ids = torch.tensor([row["input_ids"]], device=device)
    labels = torch.tensor(row["labels"], device=device)
    at = (labels != -100).nonzero().squeeze(1)
    hidden = core.model(input_ids=ids).last_hidden_state[0]
    # The token at position i is predicted from the hidden state at i - 1.
    logits = core.lm_head(hidden[at - 1]).float()
    cap = core.config.get_text_config().final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return torch.nn.functional.cross_entropy(logits, labels[at])


@torch.no_grad()
def val_loss(model, rows: list[dict], device: str) -> float:
    model.eval()
    total = 0.0
    for row in rows:
        total += target_loss(model, row, device).item()
        if device == "mps":
            torch.mps.empty_cache()
    model.train()
    return total / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = run all epochs)")
    parser.add_argument("--accumulate", type=int, default=8, help="Conversations per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--val", type=int, default=60, help="Conversations held out for validation loss")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    encoded = [e for e in (encode(tokenizer, row, args.max_tokens) for row in rows) if e]
    random.shuffle(encoded)
    val, train = encoded[: args.val], encoded[args.val :]
    learned = sum(sum(label != -100 for label in e["labels"]) for e in train) / len(train)
    print(f"{len(train)} train / {len(val)} val conversations ({len(rows) - len(encoded)} too long), {learned:.0f} target tokens each on average", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device != "cpu" else torch.float32).to(device)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = args.max_steps or math.ceil(len(train) * args.epochs / args.accumulate)
    warmup = max(1, total_steps // 20)
    schedule = lambda step: min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))  # noqa: E731

    log = (out / "log.jsonl").open("a")
    started = time.time()
    step, seen, running = 0, 0, 0.0
    order = []
    while step < total_steps:
        if not order:
            order = random.sample(range(len(train)), len(train))
        row = train[order.pop()]
        loss = target_loss(model, row, device)
        (loss / args.accumulate).backward()
        running += loss.item()
        del loss
        if device == "mps":
            # A full-length conversation needs about 25 GB here; without this the allocator's pool outgrows the machine's RAM.
            torch.mps.empty_cache()
        seen += 1
        if seen % args.accumulate:
            continue
        for group in optimizer.param_groups:
            group["lr"] = args.lr * schedule(step)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        entry = {"step": step, "of": total_steps, "loss": round(running / args.accumulate, 4), "seconds": round(time.time() - started)}
        running = 0.0
        if step % 25 == 0 or step == total_steps:
            entry["val_loss"] = round(val_loss(model, val, device), 4)
            model.save_pretrained(out / "adapter")
        print(json.dumps(entry), flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()
    model.save_pretrained(out / "adapter")
    print(f"adapter saved to {out / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
