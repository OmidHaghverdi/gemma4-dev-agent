"""Generate a submission variant from agent/ so prompts and skills stay in one place.

usage: python3 tools/make_variant.py VARIANT OUT_DIR [--adapter PEFT_DIR]
VARIANT "31b" copies agent/ unchanged; "31b-cap5" raises the time cap to 5 min; "e4b" swaps the model, the budget and
parts of prompts/system.md below (each old text must occur exactly once).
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
    "e4b": {"model": "gemma-4-e4b-it-qat-w4a16-ct", "max_tool_calls": 80, "prompt": [
        # panel24-e4b-v2: right file in 14/21 patches but 2 resolved. E4B guessed a fix, never
        # wrote a check script (31B: ~3/task), submitted after ~114 of 270 s, once with tests failing.
        ("2. Understand the cause from the code you read.",
         "2. Understand the cause from the code you read. Before editing, write one sentence: which input"
         " triggers the bug, which line mishandles it, and what the issue says should happen instead."),
        ("4. Verify: `python3 /tmp/t/tests.py` on the changed file, and at most two short scripts in /tmp."
         " Fix any regressions you caused.",
         "4. Verify, always (you are fast: most tasks leave you over 2 minutes here):\n"
         "   a. Write ONE check script that runs the issue's example and asserts the result the issue expects:"
         " `run_command` with `cat > /tmp/check.py <<'EOF'` ... `EOF` then `python3 /tmp/check.py`."
         " Existing tests passing does not prove the issue is fixed; this check does.\n"
         "   b. `python3 /tmp/t/tests.py path/to/changed_file.py`.\n"
         "   c. If the check or a test fails, your fix is wrong or incomplete: fix the source and rerun both."
         " Never submit while they fail, unless under 25% of the budget is left."),
        ("No scripts before the first edit; at most two after it.",
         "No scripts before the first edit; after it, /tmp/check.py and up to three reruns or variants."),
    ]},
    # Terse issues (<300 chars, e.g. "preserve newlines" + a link) are 46/103 sound tasks; 31B solves
    # 33% of them vs 64% of detailed ones, mostly by running out of time with no edit.
    "31b-terse": {"prompt": [
        ("3. Edit the source.",
         "   If the issue is only a title or a sentence plus a link you cannot open, no more detail exists."
         " Read the named function and its existing tests, pick the most likely defect (edge cases: empty"
         " input, trailing newline, off-by-one, wide characters, None, a missing branch next to similar"
         " ones) and edit by call 10. A guessed fix can pass the hidden tests; no edit never does.\n"
         "3. Edit the source."),
    ]},
    # Time-cap test: 5.0 min is the most the 10.5 h rule allows (STATUS "Time-cap projection").
    "31b-cap5": {"max_time_minutes": 5.0},
    # Budget style of the public 0.22/0.24 notebooks: few tool calls, long cap (theirs: 28 calls,
    # 8 min, 240 s timeout). 8 min x 120 tasks could pass 12 h if the call cap does not bind for
    # our agent, so 5.5 min (worst case ~10.9 h scorer-calibrated, STATUS "Time-cap projection").
    "31b-b28": {"max_tool_calls": 28, "max_time_minutes": 5.5, "timeout_seconds": 240},
    # Oct 31 field check: the best verified public config (Idris v24, LB 0.24, third_party/idris_v24)
    # credits Gemma's recommended sampling (temperature 1.0 + top_k 64) for 0.18 -> 0.24 and uses
    # thinking 4096 / output 8192 with 28 calls / 8 min.
    # v24 on E4B: the small-model candidate with the strongest public 31B recipe.
    "v24": {"base": "third_party/idris_v24"},  # unchanged (LB 0.20 for us, 57867643)
    "v24-e4b": {"base": "third_party/idris_v24", "model": "gemma-4-e4b-it-qat-w4a16-ct"},
    # v24 + our localiser (loc.py: Hit@5 82% on the public tasks vs grep+BM25 61% in public notes):
    # one install call, then loc.py replaces the single git grep. Edit tools stay v24's.
    # Nov 5 failure report: write_file to /tmp is rejected by the harness ("escapes workspace root")
    # 15-20 times per 24 tasks; scratch scripts go through run_command, so drop write_file.
    "v24-loc": {"base": "third_party/idris_v24", "add_toolkit": True, "prompt": [
        ("- Search once with `git grep -n \"SPECIFIC_TOKEN\" -- '*.py' | head -20`. Use the most specific"
         " identifier or error string from the issue.",
         "- Your first tool call: `run_skill_script` with skill_name=\"toolkit\" and"
         " file_path=\"scripts/install.py\" (its own tool, never inside run_command).\n"
         "- Then rank files once: `run_command` with `python3 /tmp/t/loc.py <<'EOF'`, the issue title, key"
         " sentences, identifiers and traceback lines, then `EOF`. It prints the likely files and symbols.\n"
         "- If loc.py is unavailable, search once with `git grep -n \"SPECIFIC_TOKEN\" -- '*.py' | head -20`."),
    ]},
    # Our E4B agent with v24's sampling (E4B is fast, so the bigger thinking/output budget costs little).
}

VARIANTS["e4b-s"] = {**VARIANTS["e4b"], "sampling": {"top_k": 64, "max_output_tokens": 8192},
                     "thinking_budget": 4096}
# Two attempts per task (Nov 4 research: E4B wastes most of its time; a richer scaffold is the only
# measured Gemma-specific gain and it was for E4B; best-of-n by a check is the literature's selection
# step). /tmp/t/attempt.py saves an attempt and reverts, then restores the best (first PASS, else last).
VARIANTS["e4b-2try"] = {**VARIANTS["e4b"], "prompt": VARIANTS["e4b"]["prompt"] + [
    ("5. Run `git diff`. Make sure it contains only intended source changes, then call `submit_patch`."
     " That ends the task, so do it last.",
     "5. Second attempt, only if /tmp/check.py still fails after one repair, or you doubt the fix:\n"
     "   a. `python3 /tmp/t/attempt.py save FAIL` (or PASS): it saves your fix and reverts the tree.\n"
     "   b. Make a DIFFERENT fix: another cause, another function, or the next file in loc.py's list."
     " Rerun /tmp/check.py, then `python3 /tmp/t/attempt.py save PASS` or `save FAIL`.\n"
     "   c. `python3 /tmp/t/attempt.py best` restores the best attempt (the first that passed).\n"
     "   If the first check passes, skip this step. With under 25% of the budget left, skip it too.\n"
     "6. Run `git diff`. Make sure it contains only intended source changes, then call `submit_patch`."
     " That ends the task, so do it last."),
]}

VARIANTS["v24-loc-nw"] = {**VARIANTS["v24-loc"], "drop_tools": ["write_file"]}
# The only measured Gemma-specific gain for E4B: the scaffold study's "max" setup (nine-rule prompt,
# code-graph tools, analyzer sub-agent), unchanged; see third_party/scaffold_max/SOURCE.md.
VARIANTS["e4b-mx"] = {"base": "third_party/scaffold_max"}


def main():
    name, out = sys.argv[1], sys.argv[2]
    over = VARIANTS[name]
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, over.get("base", "agent")), out,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "SOURCE.md"))
    if "model" in over:
        p = os.path.join(out, "agent.yaml")
        s = open(p).read()
        s, n = re.subn(r"(?m)^model: .*$", f"model: {over['model']}", s)
        assert n == 1, "agent.yaml must have exactly one top-level model line"
        open(p, "w").write(s)
    if "thinking_budget" in over:
        p = os.path.join(out, "configs", "sampling.yaml")
        s = open(p).read()
        s, n = re.subn(r"(?m)^(\s+thinking_budget:) .*$", rf"\g<1> {over['thinking_budget']}", s)
        assert n == 1, "sampling.yaml must have exactly one thinking_budget"
        open(p, "w").write(s)
    for tool in over.get("drop_tools", []):
        p = os.path.join(out, "agent.yaml")
        s = open(p).read()
        s, n = re.subn(rf"(?m)^  - {tool}\n", "", s)
        assert n == 1, f"agent.yaml must list {tool} once"
        open(p, "w").write(s)
    if over.get("add_toolkit"):
        shutil.copytree(os.path.join(ROOT, "agent", "skills", "toolkit"), os.path.join(out, "skills", "toolkit"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        p = os.path.join(out, "agent.yaml")
        s = open(p).read()
        assert "skills:" not in s
        s, n = re.subn(r"(?m)^(generate_content_config: .*)$", r"skills:\n  - skills/toolkit\n\g<1>", s)
        assert n == 1
        open(p, "w").write(s)
    for key, val in over.get("sampling", {}).items():
        p = os.path.join(out, "configs", "sampling.yaml")
        s = open(p).read()
        s, n = re.subn(rf"(?m)^{key}: .*$", f"{key}: {val}", s)
        assert n <= 1, f"sampling.yaml has {key} twice"
        if n == 0:
            s = re.sub(r"(?m)^(top_p: .*)$", rf"\g<1>\n{key}: {val}", s, count=1)
            assert f"{key}: {val}" in s, f"could not add {key}"
        open(p, "w").write(s)
    if "prompt" in over:
        p = os.path.join(out, "prompts", "system.md")
        s = open(p).read()
        for old, new in over["prompt"]:
            assert s.count(old) == 1, f"system.md must contain exactly once: {old[:60]}"
            s = s.replace(old, new)
        open(p, "w").write(s)
    for key in ("max_time_minutes", "max_tool_calls", "max_turns", "timeout_seconds"):
        if key in over:
            p = os.path.join(out, "eval_config.yaml")
            s = open(p).read()
            s, n = re.subn(rf"(?m)^(\s+{key}:) .*$", rf"\g<1> {over[key]}", s)
            assert n == 1, f"eval_config.yaml must have exactly one {key}"
            open(p, "w").write(s)
    if "--adapter" in sys.argv:
        # PEFT dir from tools/mlx_to_peft.py -> adapters/<name>/, referenced by agent.yaml.
        src = sys.argv[sys.argv.index("--adapter") + 1]
        aname = os.path.basename(os.path.normpath(src))
        shutil.copytree(src, os.path.join(out, "adapters", aname))
        p = os.path.join(out, "agent.yaml")
        s = open(p).read()
        assert not re.search(r"(?m)^adapter:", s), "agent.yaml already names an adapter"
        s, n = re.subn(r"(?m)^(model: .*)$", rf"\g<1>\nadapter: {aname}", s)
        assert n == 1
        open(p, "w").write(s)
    print(f"wrote {name} variant to {out}")


if __name__ == "__main__":
    main()
