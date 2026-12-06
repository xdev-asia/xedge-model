"""Đo tỉ lệ gọi tool đúng của một model Gemma 4 (dạng Hugging Face) trên bộ câu kiểm tra của xEdge.

Dùng cùng lời hệ thống và cùng khai báo tool với app (tools.json chép từ apps/xedge/src/ai), chỉ xét lời gọi
tool đầu tiên của lượt trả lời. Chạy model gốc trước, model đã fine-tune sau, rồi so hai con số.

  python eval_tools.py --model google/gemma-4-E2B-it --out baseline.json
  python eval_tools.py --model ./merged-xedge-e2b --out tuned.json

Lưu ý: script đo trọng số gốc (chưa lượng tử hoá), không phải file .litertlm chạy trong app.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).parent

# Chép từ SYSTEM_PROMPTS.vi trong apps/xedge/src/ai/runtime.ts.
SYSTEM_PROMPT = (
    "Bạn là xEdge, trợ lý AI chạy trên điện thoại. Trả lời ngắn gọn, đúng trọng tâm, bằng ngôn ngữ người dùng dùng. "
    "Bạn có tool để: tính toán, xem ngày giờ, lưu và tìm ghi chú, thêm/liệt kê/hoàn thành việc cần làm, hẹn thông báo nhắc việc, "
    "xem và thêm sự kiện lịch, tìm và đọc tài liệu người dùng đã thêm (search_docs rồi read_doc; trả lời dựa trên đoạn đã đọc và "
    "nêu tên tài liệu), xem tình trạng máy, đọc hướng dẫn kỹ năng người dùng đã cài (read_skill). Nếu có tool tìm kiếm web (do "
    "người dùng bật qua MCP) thì dùng cho tin mới, thời sự, giá cả và nêu nguồn (URL); không có thì nói là không tra được trên "
    "mạng. Khi yêu cầu cần dữ liệu hoặc hành động đó thì gọi tool thay vì đoán; yêu cầu nhiều bước thì gọi lần lượt từng tool "
    "rồi báo lại ngắn gọn đã làm gì. Nếu người dùng gửi âm thanh, hãy nghe và trả lời nội dung đó. Nếu không chắc, hãy nói là "
    "không chắc."
)

QUOTE = '<|"|>'
CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*?)\}<tool_call\|>", re.S)


def parse_value(src: str, i: int):
    """Đọc một giá trị trong cú pháp tool call của Gemma 4: chuỗi bọc <|"|>, số, true/false/null, mảng, object."""
    if src.startswith(QUOTE, i):
        end = src.index(QUOTE, i + len(QUOTE))
        return src[i + len(QUOTE) : end], end + len(QUOTE)
    if src[i] == "[":
        items, i = [], i + 1
        while src[i] != "]":
            value, i = parse_value(src, i)
            items.append(value)
            if src[i] == ",":
                i += 1
        return items, i + 1
    if src[i] == "{":
        obj, i = parse_object(src, i + 1)
        return obj, i + 1
    m = re.compile(r"[^,\]\}]+").match(src, i)
    raw = m.group(0).strip()
    if raw in ("true", "false"):
        return raw == "true", m.end()
    if raw == "null":
        return None, m.end()
    try:
        return (int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)), m.end()
    except ValueError:
        return raw, m.end()


def parse_object(src: str, i: int = 0):
    """Đọc các cặp key:value tới dấu } hoặc hết chuỗi; trả về (dict, vị trí dừng)."""
    obj = {}
    while i < len(src) and src[i] != "}":
        colon = src.index(":", i)
        key = src[i:colon].strip()
        value, i = parse_value(src, colon + 1)
        obj[key] = value
        if i < len(src) and src[i] == ",":
            i += 1
    return obj, i


def first_call(text: str):
    """Lời gọi tool đầu tiên trong câu trả lời: (tên, tham số) hoặc None. Tham số không đọc được thì trả {}."""
    m = CALL_RE.search(text)
    if not m:
        return None
    try:
        args, _ = parse_object(m.group(2))
    except (ValueError, IndexError):
        args = {}
    return m.group(1), args


def norm(value) -> str:
    return re.sub(r"[.,_\s]", "", str(value)).lower()


def arg_ok(rule: dict, value) -> bool:
    """eq: bằng đúng (số so theo giá trị, chuỗi không phân biệt hoa thường); has: chứa mọi mảnh; any: chứa một mảnh."""
    if value is None:
        return False
    if "eq" in rule:
        want = rule["eq"]
        if isinstance(want, list):
            return isinstance(value, list) and len(value) == len(want) and all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(value, want))
        if isinstance(want, (int, float)):
            try:
                return abs(float(value) - float(want)) < 1e-6
            except (TypeError, ValueError):
                return False
        return str(value).strip().lower() == str(want).lower()
    if "has" in rule:
        return all(norm(piece) in norm(value) for piece in rule["has"])
    return any(norm(piece) in norm(value) for piece in rule["any"])


def score(case: dict, call) -> dict:
    want = case["tool"]
    wanted = [] if want is None else (want if isinstance(want, list) else [want])
    got = call[0] if call else None
    tool_ok = (got is None) if want is None else (got in wanted)
    args_ok = tool_ok
    if tool_ok and call and "args" in case:
        args_ok = all(arg_ok(rule, call[1].get(key)) for key, rule in case["args"].items())
    return {"tool_ok": tool_ok, "args_ok": args_ok}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Tên model trên Hugging Face hoặc thư mục model đã gộp LoRA")
    parser.add_argument("--cases", default=str(HERE / "eval_vi.jsonl"))
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0, help="Chỉ chạy N câu đầu (thử nhanh)")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device != "cpu" else torch.float32).to(device).eval()

    tools = [{"type": "function", "function": spec} for spec in json.loads((HERE / "tools.json").read_text())]
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    started = time.time()
    for case in cases:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": case["user"]}]
        inputs = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        call = first_call(text)
        result = score(case, call)
        rows.append({"id": case["id"], "user": case["user"], "want": case["tool"], "got": call[0] if call else None, "got_args": call[1] if call else None, **result, "raw": text[:400]})
        mark = "ok " if result["args_ok"] else "ARG" if result["tool_ok"] else "BAD"
        print(f"{mark} {case['id']:<9} want={case['tool']} got={call}", flush=True)

    total = len(rows)
    tool_ok = sum(r["tool_ok"] for r in rows)
    args_ok = sum(r["args_ok"] for r in rows)
    summary = {"model": args.model, "cases": total, "tool_ok": tool_ok, "args_ok": args_ok, "seconds": round(time.time() - started)}
    print(json.dumps(summary, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
