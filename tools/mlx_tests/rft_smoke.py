"""Does an adapter keep the step types of the served runs? (Mac, repo root, venv)

usage: python3 tools/mlx_tests/rft_smoke.py [ADAPTER_DIR ...] [--data data/rft] [--n 40] [--max-tokens 600]

For held-out rows of tools/build_rft.py (prompt token ids exactly as served), generate the next step
greedily with the base model and with each adapter, and compare its type with what the model did in
the resolved run: a call of the same tool, or the final text answer. Prints per model:
  same tool / other tool / text instead of a call / call instead of the final text / empty.
"call instead of the final text" is the LoRA v2 failure (it never ended a session); "empty" the v1 one.
An adapter should be no worse than BASE on every column before it gets a Kaggle run.
"""
import collections
import json
import re
import sys

import yaml
from mlx_lm import generate, load

args = sys.argv[1:]
val = lambda name, d: args[args.index(name) + 1] if name in args else d
data, n, max_tokens = val("--data", "data/rft"), int(val("--n", 40)), int(val("--max-tokens", 600))
paths = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--data", "--n", "--max-tokens"))]
cfg = yaml.safe_load(open("tools/mlx_lora_e4b_rft.yaml"))
rows = [json.loads(l) for l in open(f"{data}/valid.jsonl")]
# All final answers first (few, and the ones that matter most), then tool steps up to n rows.
rows = [r for r in rows if r["kind"] == "text"] + [r for r in rows if r["kind"] != "text"]
rows = rows[:n]


def kind(text):
    text = re.split(r"<\|tool_response>|<turn\|>", text)[0] if "<|tool_call>" not in text else text
    m = re.search(r"<\|tool_call>call:(\w+)", text)
    if m:
        return "tool:" + m.group(1)
    body = re.sub(r"(?s)^.*?<channel\|>", "", text)  # drop the thought
    return "text" if body.strip() else "empty"


for label, adapter in [("BASE", None)] + [(p, p) for p in paths]:
    model, tok = load(cfg["model"], adapter_path=adapter)
    c = collections.Counter()
    for r in rows:
        out = generate(model, tok, prompt=r["prompt_ids"], max_tokens=max_tokens, verbose=False)
        k = kind(out)
        if k == "empty":
            c["empty"] += 1
        elif r["kind"] == "text":
            c["final text ok" if k == "text" else "call instead of the final text"] += 1
        elif k == "text":
            c["text instead of a call"] += 1
        else:
            c["same tool" if k == r["kind"] else "other tool"] += 1
    print(f"{label}: " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items())) + f"  ({len(rows)} rows)", flush=True)
    del model
