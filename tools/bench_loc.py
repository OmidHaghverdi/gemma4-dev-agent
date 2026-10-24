"""Measure loc.py Hit@k against the files touched by each task's gold patch.

usage: python tools/bench_loc.py DATA_DIR [--limit N] [--out rows.json]
BENCH_LOC overrides the loc.py under test.
DATA_DIR holds tasks.jsonl and snapshots/<instance_id>.tgz.
"""
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.environ.get("BENCH_LOC") or os.path.join(HERE, "..", "agent", "skills", "toolkit", "scripts", "loc.py")
SKIP = ("site-packages/", ".venv/", "venv/", "/.git/", "node_modules/")
KS = (1, 3, 5, 10)


def gold_files(patch):
    files = re.findall(r"^\+\+\+ b/(\S+)", patch, re.M)
    return {f for f in files if f.endswith(".py")}


def extract(tgz, dest):
    # Only Python sources matter to loc.py; skipping the rest makes this ~10x faster.
    with tarfile.open(tgz) as t:
        members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".py")
                   and not any(x in "/" + m.name for x in SKIP)]
        t.extractall(dest, members=members, filter="data")
    entries = [e for e in os.listdir(dest) if not e.startswith(".")]
    if len(entries) == 1 and os.path.isdir(os.path.join(dest, entries[0])):
        return os.path.join(dest, entries[0])
    return dest


def main():
    data = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    tasks = [json.loads(l) for l in open(os.path.join(data, "tasks.jsonl"))][:limit]
    hits = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    rows = []
    for t in tasks:
        gold = gold_files(t["patch"])
        if not gold:
            continue
        with tempfile.TemporaryDirectory() as td:
            root = extract(os.path.join(data, "snapshots", t["instance_id"] + ".tgz"), td)
            query = t["problem_statement"] + "\n" + (t.get("hints_text") or "")
            out = subprocess.run([sys.executable, "-I", LOC, "-n", "10"], input=query,
                                 capture_output=True, text=True, env={**os.environ, "LOC_ROOT": root},
                                 timeout=120).stdout
        ranked = re.findall(r"^\s*-?[\d.]+\s+(\S+\.py)", out, re.M)
        rank = next((i + 1 for i, f in enumerate(ranked) if f in gold), None)
        repo = t["repo"].split("/")[-1]
        for key in (repo, "ALL"):
            totals[key] += 1
            for k in KS:
                hits[key][k] += int(rank is not None and rank <= k)
        rows.append(dict(id=t["instance_id"], repo=repo, rank=rank, gold=sorted(gold), top=ranked[:10]))
        print(f"{t['instance_id']:<20} rank={rank}", flush=True)

    print("\nrepo         n   " + "  ".join(f"Hit@{k:<3}" for k in KS))
    for key in sorted(totals, key=lambda k: (k == "ALL", k)):
        n = totals[key]
        print(f"{key:<10} {n:>4}   " + "  ".join(f"{hits[key][k] / n:6.1%}" for k in KS))
    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
