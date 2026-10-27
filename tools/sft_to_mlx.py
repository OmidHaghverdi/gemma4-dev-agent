"""Turn SFT trajectories into mlx-lm LoRA data: one example per assistant step.

usage: python3 tools/sft_to_mlx.py MODEL_DIR OUT_DIR SFT.jsonl [SFT2.jsonl ...]
           [--tools TOOLS.json] [--max-tokens 8192] [--valid-frac 0.1] [--patch-template]

Inputs come from tools/extract_sft.py (our resolved runs) and tools/convert_kit.py (public kit).
mlx-lm's chat loader ({"messages", "tools"} + --mask-prompt) trains only on the LAST message, so
each assistant turn becomes its own example holding the history before it. Steps longer than
--max-tokens are dropped (mlx-lm would truncate the target away), as are steps whose rendered
prompt is not a prefix of the rendered example (the loss mask would be wrong).

mlx-lm passes no enable_thinking to the chat template, but vLLM serves with thinking on (a
<|think|> line in the system turn). --patch-template edits MODEL_DIR/chat_template.jinja so
thinking defaults to on; run it once on your local model copy before training.
Validation holds out whole tasks (by task_id), so it measures transfer to unseen tasks.
"""
import hashlib
import json
import os
import random
import sys
from collections import Counter

from transformers import AutoTokenizer

THINK_OFF = "{%- set enable_thinking = enable_thinking | default(false) -%}"
THINK_ON = "{%- set enable_thinking = enable_thinking | default(true) -%}"


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def patch_template(model_dir):
    path = os.path.join(model_dir, "chat_template.jinja")
    src = open(path).read()
    if THINK_ON in src:
        return "already patched"
    if THINK_OFF not in src:
        sys.exit(f"{path}: enable_thinking default line not found; patch it by hand")
    open(path, "w").write(src.replace(THINK_OFF, THINK_ON))
    return "patched"


def main():
    pos = [a for i, a in enumerate(sys.argv[1:], 1)
           if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
    model_dir, out_dir, inputs = pos[0], pos[1], pos[2:]
    max_tokens = int(opt("--max-tokens", 8192))
    valid_frac = float(opt("--valid-frac", 0.1))
    default_tools = json.load(open(opt("--tools", ""))) if "--tools" in sys.argv else None
    if "--patch-template" in sys.argv:
        print("chat template:", patch_template(model_dir))
    tok = AutoTokenizer.from_pretrained(model_dir)

    def render(msgs, tools, gen):
        return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen,
                                       enable_thinking=True)

    trajs = [json.loads(l) for f in inputs for l in open(f)]
    tasks = sorted({t.get("task_id") or t["id"] for t in trajs})
    # Stable split: the same task always lands on the same side.
    valid = {t for t in tasks if int(hashlib.sha1(t.encode()).hexdigest(), 16) % 1000 < valid_frac * 1000}
    stats, rows = Counter(), {"train": [], "valid": []}
    for t in trajs:
        tools = t.get("tools") or default_tools
        if not tools:
            sys.exit(f"{t['id']}: no tool schemas; pass --tools (convert_kit.py writes *.tools.json)")
        split = "valid" if (t.get("task_id") or t["id"]) in valid else "train"
        msgs = t["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            stats["steps"] += 1
            prompt, full = render(msgs[:i], tools, True), render(msgs[:i + 1], tools, False)
            if not full.startswith(prompt):
                stats["drop_prefix_mismatch"] += 1
                continue
            n = len(tok(full, add_special_tokens=False)["input_ids"])
            if n > max_tokens:
                stats["drop_too_long"] += 1
                continue
            rows[split].append({"messages": msgs[:i + 1], "tools": tools})
            stats[f"{split}_examples"] += 1
            stats[f"{split}_tokens"] += n
    os.makedirs(out_dir, exist_ok=True)
    for split, items in rows.items():
        random.Random(0).shuffle(items)
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
    print(dict(stats), f"| tasks {len(tasks)} (valid {len(valid)}) -> {out_dir}")


if __name__ == "__main__":
    main()
