"""Does the adapter keep the tool-call format? Generate the next assistant step for a few held-out
examples, base model vs model + adapter, and print both (run on the Mac, repo root, venv).

usage: python3 tools/mlx_tests/adapter_smoke.py [ADAPTER_DIR ...] [--n 3] [--max-tokens 400]
       default ADAPTER_DIR: adapters/e4b_lora/best

Uses data/mlx/valid.jsonl (rendered exactly as in training: the chat template with tools, thinking
on) and drops each example's last assistant message, so the reference continuation is known.
Greedy decoding, so differences come from the adapter, not sampling.
"""
import json
import sys

import yaml
from mlx_lm import generate, load

args = sys.argv[1:]
n = int(args[args.index("--n") + 1]) if "--n" in args else 3
max_tokens = int(args[args.index("--max-tokens") + 1]) if "--max-tokens" in args else 400
paths = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
paths = paths or ["adapters/e4b_lora/best"]
cfg = yaml.safe_load(open("tools/mlx_lora_e4b.yaml"))
rows = [json.loads(l) for l in open(f"{cfg['data']}/valid.jsonl")][:n]

for label, adapter in [("BASE", None)] + [(p, p) for p in paths]:
    model, tok = load(cfg["model"], adapter_path=adapter)
    for i, row in enumerate(rows):
        msgs, ref = row["messages"][:-1], row["messages"][-1]
        prompt = tok.apply_chat_template(msgs, tools=row.get("tools"), add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        print(f"\n===== {label} | example {i} =====\n{out}")
        if label == "BASE":
            print(f"----- reference -----\n{json.dumps(ref)[:600]}")
    del model
