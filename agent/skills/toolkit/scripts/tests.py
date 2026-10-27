"""Find and run the existing tests that exercise a changed source file.

usage: python3 /tmp/t/tests.py path/to/module.py [-k expr]

Picks test files that import the module or mention its name, drops the ones
that cannot even be imported (e.g. a test-only dependency missing offline),
runs at most six of them with pytest (-x, 150 s cap), and prints a short summary.
With no path it uses the source files in `git diff`.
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


def changed_sources():
    out = subprocess.run(["git", "diff", "--name-only"], cwd=ROOT, capture_output=True, text=True).stdout
    return [p for p in out.split() if p.endswith(".py") and "test" not in os.path.basename(p)]


def uncollectable(paths):
    """Test files whose import fails, with the reason (e.g. a missing module)."""
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
           "--continue-on-collection-errors", *paths]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return {}
    out = r.stdout + r.stderr
    bad = {}
    for p in re.findall(r"^ERROR (\S+\.py)", out, re.M):
        if p in paths:
            m = re.search(r"No module named '([^']+)'", out.split(f"ERROR collecting {p}", 1)[-1])
            bad[p] = f"missing module {m.group(1)}" if m else "import error"
    return bad


def main():
    args = sys.argv[1:]
    # The model often calls this without a path; use what it changed.
    if not args or args[0].startswith("-"):
        changed = changed_sources()
        if not changed:
            print(__doc__)
            print("NOTE: git diff is empty, no file has been edited yet.")
            sys.exit(2)
        args = changed[:1] + args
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
    chosen = [p for _, p in scored[:2 * MAX_FILES]]
    if not chosen:
        print(f"No test files reference {mod}. Write a small check in /tmp instead.")
        return
    # One unimportable file would stop the whole -x run with a misleading error.
    bad = uncollectable(chosen)
    if bad:
        print("Skipped (cannot be imported here, not caused by your change): "
              + ", ".join(f"{p} ({why})" for p, why in sorted(bad.items())))
    chosen = [p for p in chosen if p not in bad][:MAX_FILES]
    if not chosen:
        print(f"No runnable test files reference {mod}. Write a small check in /tmp instead.")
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
