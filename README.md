# xedge-model

Tools to fine-tune, convert and evaluate on-device language models for the xEdge app (LiteRT-LM, `.litertlm` format).

Status: experimental. No fine-tuned model has been released yet.

## Contents

| Path | What it holds |
|---|---|
| `eval/` | Tool-calling benchmark: xEdge's 15 tools (`tools.json`), 61 test prompts (`eval_vi.jsonl`), the scorer (`eval_tools.py`) and results (`results/`) |
| `prompts/` | Extra system-prompt text tried in the evaluation |
| `data/gen_train.py` | Generates synthetic tool-calling training conversations (`data/train.jsonl`, not committed; regenerate it) |
| `scripts/convert.sh` | Converts a Hugging Face model to `.litertlm` with 4-bit weights |

The test prompts, the system prompt and the tool descriptions are in Vietnamese on purpose: they are what the app sends to the model.

## Setup

Requires Python 3.12.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

Score the stock model, then the fine-tuned one, and compare:

```
.venv/bin/python eval/eval_tools.py --model google/gemma-4-E2B-it --out eval/results/baseline-gemma-4-e2b.json
```

Generate the training set (3,000 conversations, deterministic for a given seed):

```
.venv/bin/python data/gen_train.py --count 3000 --out data/train.jsonl
```

Convert to `.litertlm`:

```
PATH=.venv/bin:$PATH scripts/convert.sh google/gemma-4-E2B-it out/gemma-4-e2b
```

## Results: stock Gemma 4 E2B

Unquantized weights, greedy decoding, one run each (2026-12-06). A case passes when the first tool call names the right tool with the right arguments, or when no tool is called for a prompt that needs none.

| Setup | Right tool | Right tool and arguments | Time for 61 cases |
|---|---|---|---|
| Stock model, app system prompt | 42 / 61 (69%) | 41 / 61 (67%) | 71 s |
| + tool rules appended to the system prompt (`prompts/tool_rules_vi.txt`) | 51 / 61 (84%) | 49 / 61 (80%) | 69 s |
| Stock model, thinking on | 58 / 61 (95%) | 57 / 61 (93%) | 509 s |

Without thinking, the common failures are claiming an action was done without calling the tool, asking for details the user already gave, and calling a tool that does not exist. Weakest tools at baseline: `save_note` 0/4, `set_reminder` 1/5, `search_docs` 1/3.

Caveats: with 61 cases and a single run, differences of a few points are noise. The tool rules were written after reading the baseline failures on this same set, so their gain is optimistic until checked on fresh prompts.

## Conversion measurements

Stock models, MacBook M3 Max with 36 GB RAM (2026-12-06):

| Model | `.litertlm` size | Time | Peak memory |
|---|---|---|---|
| Qwen3-0.6B | 344 MB | 4 min | 26 GB |
| Gemma 4 E2B | 3.12 GB | 20 min | 49 GB (swapping) |
| Gemma 4 E4B | failed | killed after 29 min | 88 GB |

## License

Apache-2.0, see `LICENSE`.
