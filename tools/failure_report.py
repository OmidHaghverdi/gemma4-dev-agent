"""Why did each task fail? One row per task of a practice run, with a failure class and evidence.

usage: python3 tools/failure_report.py RUN_DIR [RUN_DIR ...] --tasks data/comp/tasks.jsonl [--cap-min 8]

RUN_DIR is a downloaded panel notebook output (report.csv + results/agent/{traces,patches,test_outputs}).
tasks.jsonl (competition data, gitignored) gives each task's reference patch, to tell a wrong file
from a wrong fix. Classes, first match wins:
  solved
  no patch: out of time      - no source change, run ended at the time cap
  no patch: out of calls     - no source change, the tool-call budget ran out
  no patch: edits failed     - it tried to edit (edit_file / write_file / edit.py) but no change stuck
  no patch: never edited     - it stopped (or was stopped) without trying to edit
  wrong file                 - a patch, but none of the files the reference fix touches
  breaks the code            - right file, and the tests fail to even import/collect
  wrong or partial fix       - right file, tests run, hidden tests still fail
Prints a table per run, the class counts, and the reference files for each failure.
"""
import ast
import csv
import json
import os
import re
import sys
from collections import Counter

args = sys.argv[1:]
tasks_path = args[args.index("--tasks") + 1] if "--tasks" in args else "data/comp/tasks.jsonl"
cap_s = 60 * float(args[args.index("--cap-min") + 1]) if "--cap-min" in args else None
runs = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--tasks", "--cap-min"))]
tasks = {t["instance_id"]: t for t in map(json.loads, open(tasks_path))}


def files_in(patch):
    return set(re.findall(r"^\+\+\+ b/(\S+)", patch or "", re.M))


def as_obj(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return x
    return x


def trace_facts(path):
    """Edit attempts, edit successes and time of the first successful edit, from an ATIF trace."""
    facts = {"edit_tries": 0, "edit_ok": 0, "first_edit_s": None, "tests_run": 0, "calls": Counter()}
    if not os.path.exists(path):
        return facts
    for step in json.load(open(path)).get("steps", []):
        calls = as_obj(step.get("tool_calls")) or []
        if not isinstance(calls, list):
            continue
        obs = str(step.get("observation", ""))
        for c in calls:
            name = c.get("function_name", "")
            a = c.get("arguments", {}) or {}
            cmd = a.get("command", "") if isinstance(a, dict) else ""
            facts["calls"][name] += 1
            is_edit = name in ("edit_file", "write_file") or "/tmp/t/edit.py" in cmd
            if "pytest" in cmd or "/tmp/t/tests.py" in cmd:
                facts["tests_run"] += 1
            if not is_edit:
                continue
            facts["edit_tries"] += 1
            failed = re.search(r"(?i)error|not found|no match|INVALID_ARGUMENTS|not present|refus", obs[:600])
            if not failed:
                facts["edit_ok"] += 1
                if facts["first_edit_s"] is None:
                    e = as_obj(c.get("extra")) or {}
                    facts["first_edit_s"] = e.get("elapsed_s") if isinstance(e, dict) else None
    return facts


def classify(row, facts, patch, gold, test_log, cap):
    if row["resolved"].lower() == "true":
        return "solved"
    secs, ncalls = float(row["seconds"] or 0), int(float(row["tool_calls"] or 0))
    if not patch.strip():
        if cap and secs >= cap - 15:
            return "no patch: out of time"
        if "budget" in (row.get("error") or "").lower() or ncalls >= 28 and facts["edit_ok"] == 0:
            return "no patch: out of calls"
        if facts["edit_tries"]:
            return "no patch: edits failed"
        return "no patch: never edited"
    if gold and not (files_in(patch) & gold):
        return "wrong file"
    if re.search(r"(?i)(ImportError|ModuleNotFoundError|SyntaxError|IndentationError|errors? during collection)",
                 test_log[-4000:]):
        return "breaks the code"
    return "wrong or partial fix"


for run in runs:
    rows = list(csv.DictReader(open(os.path.join(run, "report.csv"))))
    res = os.path.join(run, "results", "agent")
    cap = cap_s
    if cap is None:
        timeouts = [float(r["seconds"]) for r in rows if "timed out" in (r.get("error") or "").lower()]
        cap = max(timeouts) if timeouts else max(float(r["seconds"] or 0) for r in rows)
    counts = Counter()
    print(f"\n### {run}  ({len(rows)} tasks, time cap ~{cap:.0f} s)")
    print("| task | class | s | calls | edits ok/tried | tests run | patch files | reference files |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["id"]):
        tid = r["id"]
        pp = os.path.join(res, "patches", f"{tid}.patch")
        patch = open(pp).read() if os.path.exists(pp) else ""
        tl = os.path.join(res, "test_outputs", f"{tid}.log")
        test_log = open(tl, errors="replace").read() if os.path.exists(tl) else (r.get("test_tail") or "")
        gold = files_in(tasks.get(tid, {}).get("patch", ""))
        f = trace_facts(os.path.join(res, "traces", f"trace_{tid}.json"))
        k = classify(r, f, patch, gold, test_log, cap)
        counts[k] += 1
        print(f"| {tid} | {k} | {float(r['seconds'] or 0):.0f} | {r['tool_calls']} | {f['edit_ok']}/{f['edit_tries']} | "
              f"{f['tests_run']} | {', '.join(sorted(files_in(patch))) or '-'} | {', '.join(sorted(gold))} |")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.most_common()))
