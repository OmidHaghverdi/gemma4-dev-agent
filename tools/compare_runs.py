"""Compare practice runs task by task.

usage: python3 tools/compare_runs.py runs/<a> runs/<b> [runs/<c> ...]

Each run dir holds report.csv and results/agent/traces/ (kaggle kernels output).
Prints a per-task resolved matrix, per-repo totals, and per-run health metrics:
no-patch runs, cap timeouts, early text endings, raw tool-call text, probe-script
time share, runs with a check script after the first edit, submits whose last
tests.py run failed, and median first-edit time.
"""
import csv
import json
import os
import re
import statistics
import sys

PROBE = re.compile(r"python3? +-c|python3? *<<|cat *<<'?EOF'? *> */tmp|cat *> */tmp|python3 /tmp/(?!t/)")
EDIT = re.compile(r"edit\.py|sed -i")


def load(run):
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(run, "report.csv")))}
    tdir = os.path.join(run, "results", "agent", "traces")
    for tid, r in rows.items():
        path = os.path.join(tdir, f"trace_{tid}.json")
        r["trace"] = json.load(open(path)) if os.path.exists(path) else None
    return rows


def health(rows):
    n = len(rows)
    no_patch = sum(r["patch_chars"] == "0" for r in rows.values())
    timeouts = sum("timeout" in r["error"] for r in rows.values())
    early = sum("without calling submit_patch" in r["error"] for r in rows.values())
    raw = probe_t = total_t = checked = submit_red = 0
    first_edits = []
    for r in rows.values():
        d = r["trace"]
        if not d:
            continue
        prev, first, check, last_exit, submitted = 0.0, None, False, None, False
        for s in d["steps"]:
            obs = str((s.get("observation") or {}).get("content", ""))
            if s["source"] == "agent" and "<|tool_call>" in (s.get("message") or ""):
                raw += 1
            for c in s.get("tool_calls") or []:
                e = c["extra"].get("elapsed_s", 0)
                gap, prev = e - prev, e
                total_t += gap
                cmd = c["arguments"].get("command", "") if isinstance(c["arguments"], dict) else ""
                if c["function_name"] == "run_command" and PROBE.search(cmd) and not EDIT.search(cmd):
                    probe_t += gap
                    check = check or first is not None
                if "/tmp/t/tests.py" in cmd and (m := re.search(r"exit=(\d+)", obs)):
                    last_exit = m.group(1)
                submitted = submitted or c["function_name"] == "submit_patch"
                if first is None and c["function_name"] == "run_command" and EDIT.search(cmd):
                    first = e
        if first is not None:
            first_edits.append(first)
        checked += check
        submit_red += submitted and last_exit not in (None, "0")
    secs = [float(r["seconds"]) for r in rows.values()]
    return dict(n=n, resolved=sum(r["resolved"] == "True" for r in rows.values()), no_patch=no_patch,
                cap_timeouts=timeouts, early_text_end=early, raw_toolcall_msgs=raw,
                probe_time_share=f"{probe_t / total_t:.0%}" if total_t else "-",
                check_after_edit=checked, submit_tests_red=submit_red,
                median_first_edit_s=round(statistics.median(first_edits)) if first_edits else None,
                mean_s=round(statistics.mean(secs)))


def main():
    runs = sys.argv[1:]
    data = [load(r) for r in runs]
    names = [os.path.basename(r.rstrip("/")) for r in runs]
    ids = sorted(set().union(*data), key=lambda t: (t.split("_")[0], t))
    w = max(len(n) for n in names)
    print("task".ljust(16) + " ".join(n[-w:].rjust(w) for n in names))
    for t in ids:
        cells = []
        for d in data:
            r = d.get(t)
            cells.append(("-" if r is None else ("Y" if r["resolved"] == "True" else ".")).rjust(w))
        print(t.ljust(16) + " ".join(cells))
    print()
    repos = sorted({t.split("_")[0] for t in ids})
    for repo in repos:
        print(f"{repo:<16}" + " ".join(str(sum(r["resolved"] == "True" for k, r in d.items()
                                              if k.startswith(repo + "_"))).rjust(w) for d in data))
    print()
    hs = [health(d) for d in data]
    for key in hs[0]:
        print(f"{key:<22}" + " ".join(str(h[key]).rjust(w) for h in hs))
    if len(data) >= 2:
        common = set.intersection(*(set(d) for d in data))
        solved = [{t for t in common if d[t]["resolved"] == "True"} for d in data]
        print(f"\ncommon tasks {len(common)}: union {len(set.union(*solved))}, "
              f"solved in all {len(set.intersection(*solved))}")


if __name__ == "__main__":
    main()
