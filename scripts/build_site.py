"""Build the data file behind the dataset browser at https://xdev.asia/apps/xedge/model/dataset/.

The training file repeats the system prompt and the tool declarations in every row; here they are stored once and
referenced by index, which shrinks 21 MB to a size a browser can load in one request.

  python scripts/build_site.py

Then copy out/site/data.json to public/assets/apps/xedge/model/data.json in xdev-asia/site.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Result files to show next to each test case, in display order.
RUNS = [
    ("baseline-gemma-4-e2b.json", "Stock"),
    ("gemma-4-e2b-rules.json", "Stock + rules"),
    ("gemma-4-e2b-thinking.json", "Stock, thinking"),
    ("xedge-e2b-v1.json", "xEdge E2B v1"),
]


def index_of(pool: list, seen: dict, value) -> int:
    key = json.dumps(value, sort_keys=True, ensure_ascii=False)
    if key not in seen:
        seen[key] = len(pool)
        pool.append(value)
    return seen[key]


def main() -> None:
    rows = [json.loads(line) for line in (ROOT / "data/train.jsonl").read_text().splitlines() if line.strip()]
    systems, tools, toolsets = [], [], []
    seen_systems, seen_tools, seen_toolsets = {}, {}, {}
    conversations = []
    for row in rows:
        system, *turns = row["messages"]
        offered = [index_of(tools, seen_tools, tool["function"]) for tool in row["tools"]]
        messages = []
        for turn in turns:
            if turn["role"] == "user":
                messages.append(["u", turn["content"]])
                continue
            responses = turn.get("tool_responses", [])
            for i, call in enumerate(turn.get("tool_calls", [])):
                result = responses[i]["response"] if i < len(responses) else None
                messages.append(["c", call["function"]["name"], call["function"]["arguments"], result])
            if turn["content"]:
                messages.append(["a", turn["content"]])
        conversations.append(
            {
                "s": index_of(systems, seen_systems, system["content"]),
                "t": index_of(toolsets, seen_toolsets, offered),
                "m": messages,
            }
        )

    cases = [json.loads(line) for line in (ROOT / "eval/eval_vi.jsonl").read_text().splitlines() if line.strip()]
    runs = []
    for file, label in RUNS:
        result = json.loads((ROOT / "eval/results" / file).read_text())
        by_id = {r["id"]: r for r in result["rows"]}
        runs.append(
            {
                "label": label,
                "summary": result["summary"],
                "rows": {
                    case["id"]: [by_id[case["id"]]["tool_ok"], by_id[case["id"]]["args_ok"], by_id[case["id"]]["raw"]]
                    for case in cases
                    if case["id"] in by_id
                },
            }
        )

    out = ROOT / "out/site/data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"systems": systems, "tools": tools, "toolsets": toolsets, "conversations": conversations, "cases": cases, "runs": runs}
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{len(conversations)} conversations, {len(cases)} test cases, {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
