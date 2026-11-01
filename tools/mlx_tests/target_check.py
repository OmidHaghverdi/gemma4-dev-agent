"""Which training targets render as (nearly) nothing? An example whose trained turn is empty teaches
the model to stop at once (adapter_smoke: 4-5 of 30 held-out steps empty with LoRA v1, 0 for base).

usage: python3 tools/mlx_tests/target_check.py [--show 5]     (Mac, repo root, venv; tokenizer only)
Renders every example of data/mlx/{train,valid}.jsonl exactly as the trainer does (ChatDataset,
mask_prompt) and reports the trained-token counts, the share of short targets, and what they are.
"""
import collections
import json
import sys

import yaml
from mlx_lm.tuner.datasets import ChatDataset
from transformers import AutoTokenizer

show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 5
cfg = yaml.safe_load(open(sys.argv[sys.argv.index("-c") + 1] if "-c" in sys.argv else "tools/mlx_lora_e4b.yaml"))
tok = AutoTokenizer.from_pretrained(cfg["model"])
for split in ("train", "valid"):
    rows = [json.loads(l) for l in open(f"{cfg['data']}/{split}.jsonl")]
    ds = ChatDataset(rows, tok, mask_prompt=True)
    lens, short, kinds = [], [], collections.Counter()
    for i, row in enumerate(rows):
        tokens, offset = ds.process(row)
        target = tokens[offset:]
        text = tok.decode(target)
        last = row["messages"][-1]
        kind = ("tool_call" if last.get("tool_calls") else "text") + ("+reasoning" if last.get("reasoning") else "")
        kinds[kind] += 1
        lens.append(len(target))
        if len(target) <= 8:
            short.append((i, kind, len(target), text))
    lens.sort()
    print(f"{split}: {len(rows)} examples, kinds {dict(kinds)}; trained tokens min {lens[0]}, "
          f"p10 {lens[len(lens) // 10]}, median {lens[len(lens) // 2]}; <= 8 tokens: {len(short)}")
    for i, kind, n, text in short[:show]:
        print(f"   #{i} {kind}, {n} tokens: {text!r}")
    msg = rows[short[0][0]]["messages"][-1] if short else None
    if msg:
        print(f"   first short example's last message: {json.dumps(msg)[:400]}")
