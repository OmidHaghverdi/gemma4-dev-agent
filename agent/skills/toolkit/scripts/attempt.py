"""Keep up to two fix attempts and choose between them.

usage: python3 /tmp/t/attempt.py save PASS|FAIL   save the current diff as the next attempt, then revert it
       python3 /tmp/t/attempt.py best             restore the best saved attempt (first PASS, else the last one)
       python3 /tmp/t/attempt.py list             show saved attempts

PASS/FAIL is the result of your check script for that attempt. Attempts live in /tmp/attempts/.
"""
import json
import os
import subprocess
import sys

# The subprocess sandbox maps /tmp in shell commands to TEST_TMPDIR (see install.py).
DIR = os.path.join(os.environ.get("TEST_TMPDIR") or "/tmp", "attempts")


def find_root():
    if os.path.isdir("/workspace"):
        return "/workspace"
    d = os.getcwd()
    while d != "/" and not os.path.isdir(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d if d != "/" else os.getcwd()


def git(*args, inp=None):
    return subprocess.run(["git", *args], cwd=find_root(), input=inp, capture_output=True, text=True)


def load():
    p = os.path.join(DIR, "index.json")
    return json.load(open(p)) if os.path.exists(p) else []


def main():
    os.makedirs(DIR, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    attempts = load()
    if cmd == "save":
        result = (sys.argv[2] if len(sys.argv) > 2 else "FAIL").upper()
        git("add", "-N", ".")
        diff = git("diff", "HEAD").stdout
        if not diff.strip():
            print("Nothing to save: no source change yet. Edit first.")
            return
        n = len(attempts) + 1
        path = os.path.join(DIR, f"attempt{n}.diff")
        open(path, "w").write(diff)
        attempts.append({"n": n, "result": result, "path": path, "files": sorted(
            l[6:] for l in diff.splitlines() if l.startswith("+++ b/"))})
        json.dump(attempts, open(os.path.join(DIR, "index.json"), "w"))
        root = find_root()
        for f in git("diff", "--name-only", "--diff-filter=A", "HEAD").stdout.split():
            os.remove(os.path.join(root, f))  # files this attempt created
        git("reset", "-q")
        git("checkout", "--", ".")
        print(f"Saved attempt {n} ({result}, files: {', '.join(attempts[-1]['files'])}) and reverted the tree.")
        print("Now try a DIFFERENT fix (another cause, function or file), check it, then save it too, "
              "or run `python3 /tmp/t/attempt.py best` to restore the best one.")
    elif cmd == "best":
        if not attempts:
            print("No saved attempts; the current tree is kept.")
            return
        best = next((a for a in attempts if a["result"] == "PASS"), attempts[-1])
        git("checkout", "--", ".")
        r = git("apply", best["path"])
        if r.returncode:
            print(f"Could not restore attempt {best['n']}: {r.stderr.strip()}")
            return
        print(f"Restored attempt {best['n']} ({best['result']}). Run `git diff --stat`, then call submit_patch.")
    else:
        for a in attempts:
            print(f"attempt {a['n']}: {a['result']}, files {', '.join(a['files'])}")
        if not attempts:
            print("no attempts saved")


if __name__ == "__main__":
    main()
