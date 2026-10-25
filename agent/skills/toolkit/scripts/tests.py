"""Find and run the existing tests that exercise a changed source file.

usage: python3 /tmp/t/tests.py path/to/module.py [-k expr]

Picks test files that import the module or mention its name, runs at most
six of them with pytest (-x, 150 s cap), and prints a short summary.
"""
import os
import re
import subprocess
import sys


def find_root():
    """/workspace in Docker. The subprocess sandbox maps /workspace only inside
    shell commands, so walk up from the cwd to the repo instead."""
    if os.path.isdir("/workspace"):
        return "/workspace"
    d = os.getcwd()
    while d != "/" and not os.path.isdir(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d if d != "/" else os.getcwd()


ROOT = find_root()
MAX_FILES = 6


def workspace_rel(path):
    """Path relative to ROOT, accepting /workspace/..., ROOT/... or relative paths."""
    if path.startswith(ROOT.rstrip("/") + "/"):
        return path[len(ROOT.rstrip("/")) + 1:]
    return path.removeprefix("/workspace/").lstrip("/")


def test_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "node_modules"]
        for fn in filenames:
            if fn.endswith(".py") and (fn.startswith("test_") or fn.endswith("_test.py")):
                yield os.path.join(dirpath, fn)


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    target = workspace_rel(args[0])
    extra = args[1:]
    # The model sometimes believes it edited when it only planned to; say so.
    diff = subprocess.run(["git", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print("Your changes:\n" + diff if diff else "NOTE: git diff is empty, no file has been edited yet.")
    mod = os.path.splitext(target)[0].replace("/", ".")
    for prefix in ("src.", "lib."):
        mod = mod.removeprefix(prefix)
    mod = mod.removesuffix(".__init__")
    leaf = mod.rsplit(".", 1)[-1]

    scored = []
    for path in test_files():
        try:
            src = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        s = 0
        if re.search(rf"\b(from|import)\s+{re.escape(mod)}\b", src):
            s += 3
        if leaf != "__init__" and re.search(rf"\b{re.escape(leaf)}\b", src):
            s += 1
        if leaf in os.path.basename(path):
            s += 2
        if s:
            scored.append((s, os.path.relpath(path, ROOT)))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = [p for _, p in scored[:MAX_FILES]]
    if not chosen:
        print(f"No test files reference {mod}. Write a small check in /tmp instead.")
        return

    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *chosen, *extra]
    print("Running:", " ".join(cmd[1:]))
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=150)
        out = (r.stdout + r.stderr).strip().split("\n")
        tail = "\n".join(out[-40:])
        print(f"exit={r.returncode}\n{tail[-3500:]}")
    except subprocess.TimeoutExpired:
        print("Timed out after 150 s; rerun on one file or with -k to narrow it.")


if __name__ == "__main__":
    main()
