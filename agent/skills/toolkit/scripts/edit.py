"""Apply SEARCH/REPLACE blocks read from stdin to one file.

usage: python3 /tmp/t/edit.py FILE <<'EOF'
<<<<<<< SEARCH
old lines
=======
new lines
>>>>>>> REPLACE
EOF

An empty SEARCH section on a missing file creates it. A Python file that no
longer compiles after the edit is restored and the error is reported.
"""
import difflib
import os
import py_compile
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
MAX_OUT = 3000


def workspace_rel(path):
    """Path relative to ROOT, accepting /workspace/..., ROOT/... or relative paths."""
    if path.startswith(ROOT.rstrip("/") + "/"):
        return path[len(ROOT.rstrip("/")) + 1:]
    return path.removeprefix("/workspace/").lstrip("/")


def parse_blocks(text):
    blocks, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        if lines[i].strip().startswith("<<<<<<<"):
            old, new, i = [], [], i + 1
            while i < len(lines) and lines[i].strip() != "=======":
                old.append(lines[i])
                i += 1
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(">>>>>>>"):
                new.append(lines[i])
                i += 1
            if i >= len(lines):
                raise ValueError("block is missing its '>>>>>>> REPLACE' line")
            blocks.append(("\n".join(old), "\n".join(new)))
        i += 1
    if not blocks:
        raise ValueError("no '<<<<<<< SEARCH' block found on stdin")
    return blocks


def find_span(content, old):
    """Return (start, end) of the unique match of old, trying exact then
    trailing-whitespace-insensitive line matching."""
    n = content.count(old)
    if n == 1:
        s = content.index(old)
        return s, s + len(old)
    if n > 1:
        raise ValueError(f"SEARCH text matches {n} places; add surrounding lines to make it unique")
    lines = content.split("\n")
    want = [l.rstrip() for l in old.split("\n")]
    hits = [i for i in range(len(lines) - len(want) + 1)
            if [l.rstrip() for l in lines[i:i + len(want)]] == want]
    if len(hits) == 1:
        s = sum(len(l) + 1 for l in lines[:hits[0]])
        e = s + sum(len(l) + 1 for l in lines[hits[0]:hits[0] + len(want)]) - 1
        return s, e
    if len(hits) > 1:
        raise ValueError(f"SEARCH text matches {len(hits)} places; add surrounding lines to make it unique")
    raise LookupError(closest(lines, want))


def closest(lines, want):
    """Describe the region of the file most similar to the SEARCH text."""
    size, best, at = max(1, len(want)), 0.0, 0
    target = "\n".join(w.strip() for w in want)
    for i in range(max(1, len(lines) - size + 1)):
        cand = "\n".join(l.strip() for l in lines[i:i + size])
        r = difflib.SequenceMatcher(None, target, cand).quick_ratio()
        if r > best:
            best, at = r, i
    lo, hi = max(0, at - 2), min(len(lines), at + size + 2)
    shown = "\n".join(f"{k + 1:>5}| {lines[k]}" for k in range(lo, hi))
    return ("SEARCH text not found. Closest region (copy lines exactly, without the "
            f"line-number prefix):\n{shown}")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    rel = workspace_rel(sys.argv[1])
    path = os.path.join(ROOT, rel)
    try:
        blocks = parse_blocks(sys.stdin.read())
    except ValueError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if not os.path.exists(path):
        if len(blocks) == 1 and not blocks[0][0].strip():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(blocks[0][1] + "\n")
            print(f"Created {rel}")
            return
        print(f"ERROR: {rel} does not exist")
        sys.exit(1)

    with open(path) as f:
        original = f.read()
    content = original
    for n, (old, new) in enumerate(blocks, 1):
        try:
            s, e = find_span(content, old)
        except LookupError as err:
            # Tool output reaches the model JSON-encoded, so it sees every backslash
            # doubled and copies "\\x1b" for a file's "\x1b". Retry un-doubled.
            try:
                if "\\\\" not in old:
                    raise err
                s, e = find_span(content, old.replace("\\\\", "\\"))
                new = new.replace("\\\\", "\\")
                print(f"Note: block {n} matched after reading '\\\\' as '\\' (in SEARCH and REPLACE).")
            except (ValueError, LookupError) as err2:
                print(f"ERROR in block {n}: {err2}\nNo changes were written.")
                sys.exit(1)
        except ValueError as err:
            print(f"ERROR in block {n}: {err}\nNo changes were written.")
            sys.exit(1)
        content = content[:s] + new + content[e:]

    with open(path, "w") as f:
        f.write(content)
    if path.endswith(".py"):
        try:
            py_compile.compile(path, doraise=True)
        except py_compile.PyCompileError as err:
            with open(path, "w") as f:
                f.write(original)
            print(f"ERROR: edit would break syntax, file restored.\n{err.msg[-800:]}")
            sys.exit(1)

    diff = "".join(difflib.unified_diff(
        original.splitlines(True), content.splitlines(True), f"a/{rel}", f"b/{rel}", n=2))
    print(f"OK: {len(blocks)} block(s) applied to {rel}\n{diff[:MAX_OUT]}")
    if len(diff) > MAX_OUT:
        print("... (diff truncated)")


if __name__ == "__main__":
    main()
