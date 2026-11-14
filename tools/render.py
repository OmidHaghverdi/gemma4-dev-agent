"""Render Kaggle notebook scripts.

usage:
  python tools/render.py runner OUT.py MODE TASK_IDS_JSON|None CONCURRENCY [AGENT_NAME [ROUNDS]]
  python tools/render.py bench OUT.py

`runner` fills the placeholders in kaggle/runner.py. `bench` embeds
tools/bench_loc.py and the current agent loc.py in one script, so a new
loc.py can be benchmarked without re-uploading the agent dataset.
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def runner(mode, task_ids, concurrency, agent_name="agent", rounds=1):
    ids = None if task_ids == "None" else json.loads(task_ids)
    src = read("kaggle/runner.py")
    src = src.replace("\"__MODE__\"", json.dumps(mode)).replace("__TASK_IDS__", repr(ids))
    src = src.replace("__AGENT_NAME__", agent_name)
    src = src.replace("__ROUNDS__", str(int(rounds)))
    return src.replace("__CONCURRENCY__", str(int(concurrency)))


BENCH = '''"""Hit@k of the agent's loc.py on the public tasks (rendered by tools/render.py)."""
import glob, os, subprocess, sys
LOC_SRC = {loc!r}
BENCH_SRC = {bench!r}
os.makedirs("/kaggle/working/bench", exist_ok=True)
open("/kaggle/working/bench/loc.py", "w").write(LOC_SRC)
open("/kaggle/working/bench/bench_loc.py", "w").write(BENCH_SRC)
data = os.path.dirname(sorted(glob.glob("/kaggle/input/**/tasks.jsonl", recursive=True))[0])
print("data:", data, flush=True)
env = dict(os.environ, BENCH_LOC="/kaggle/working/bench/loc.py")
subprocess.run([sys.executable, "/kaggle/working/bench/bench_loc.py", data,
                "--out", "/kaggle/working/loc_rows.json"], env=env, check=True)
'''


def bench():
    return BENCH.format(loc=read("agent/skills/toolkit/scripts/loc.py"), bench=read("tools/bench_loc.py"))


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    text = runner(*sys.argv[3:8]) if kind == "runner" else bench()
    with open(out, "w") as f:
        f.write(text)
    print("wrote", out)
