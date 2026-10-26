"""Generate a submission variant from agent/ so prompts and skills stay in one place.

usage: python3 tools/make_variant.py VARIANT OUT_DIR
VARIANT "31b" copies agent/ unchanged; "e4b" swaps the model and the budget below.
"""
import os
import re
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VARIANTS = {
    "31b": {},
    # E4B decodes several times faster (public runs: ~1.8 min/task), so it gets
    # more tool calls inside the same 4.5 min cap.
    "e4b": {"model": "gemma-4-e4b-it-qat-w4a16-ct", "max_tool_calls": 80},
}


def main():
    name, out = sys.argv[1], sys.argv[2]
    over = VARIANTS[name]
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "agent"), out,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    if "model" in over:
        p = os.path.join(out, "agent.yaml")
        s = open(p).read()
        s, n = re.subn(r"(?m)^model: .*$", f"model: {over['model']}", s)
        assert n == 1, "agent.yaml must have exactly one top-level model line"
        open(p, "w").write(s)
    for key in ("max_time_minutes", "max_tool_calls", "max_turns", "timeout_seconds"):
        if key in over:
            p = os.path.join(out, "eval_config.yaml")
            s = open(p).read()
            s, n = re.subn(rf"(?m)^(\s+{key}:) .*$", rf"\g<1> {over[key]}", s)
            assert n == 1, f"eval_config.yaml must have exactly one {key}"
            open(p, "w").write(s)
    print(f"wrote {name} variant to {out}")


if __name__ == "__main__":
    main()
