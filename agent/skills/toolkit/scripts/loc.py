"""Rank source files and symbols in /workspace by relevance to an issue.

usage: python3 /tmp/t/loc.py [-n 8] <<'EOF'
<issue text, traceback, or keywords>
EOF

Signals: BM25 over function/class bodies (identifiers split on case and
underscores), exact matches of identifiers quoted in the issue, and file
paths or traceback frames mentioned in the issue. Test, doc and example
files are skipped.
"""
import ast
import math
import os
import re
import sys
from collections import Counter, defaultdict


def find_root():
    """/workspace in Docker. The subprocess sandbox maps /workspace only inside
    shell commands, so walk up from the cwd to the repo instead."""
    if os.path.isdir("/workspace"):
        return "/workspace"
    d = os.getcwd()
    while d != "/" and not os.path.isdir(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d if d != "/" else os.getcwd()


ROOT = os.environ.get("LOC_ROOT") or find_root()
SKIP_DIRS = {".git", "tests", "test", "testing", "docs", "docs_src", "doc", "examples",
             "benchmarks", "build", "dist", "node_modules", ".venv", "venv", "site-packages",
             "scripts"}
STOP = set("""a an the and or not of to in on for with by from is are was were be been it this
that as at if else when then than but so do does did can could should would will may might
i we you he she they me my our your its their there here what which who how why all any some
no yes get set use used using value values return returns none true false self cls def class
import python issue bug error fix fixes problem example expected actual behavior behaviour
version code line file work works working new old like just also one two only same""".split())
K1, B = 1.2, 0.75


def split_ident(tok):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").lower().split()
    return [p for p in parts if len(p) > 1 and p not in STOP]


def stem(tok):
    """Light suffix stripping so escaping/escaped/escapes all match escape."""
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            tok = tok[:-len(suf)]
            break
    return tok[:-1] if tok.endswith("e") and len(tok) > 4 else tok


def tokenize(text):
    out = []
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        low = tok.lower()
        if len(low) > 2 and low not in STOP:
            out.append(stem(low))
        sub = split_ident(tok)
        if sub and sub != [low]:
            out.extend(stem(s) for s in sub)
    return out


def query_identifiers(text):
    """Code-like tokens: backticked, dotted, snake_case or CamelCase."""
    ids = set(re.findall(r"`([^`\n]{2,80})`", text))
    ids |= set(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", text))
    ids |= set(re.findall(r"\b[a-z]+_[a-z0-9_]+\b", text))
    ids |= set(re.findall(r"\b[A-Z][a-z0-9]+[A-Z]\w*\b", text))
    names = set()
    for i in ids:
        for part in re.findall(r"[A-Za-z_]\w*", i):
            if len(part) > 2 and part.lower() not in STOP:
                names.add(part)
    return names


def clean_query(text):
    """Drop URLs, HTML comments and PR-template checkboxes: on terse issues
    ("Fixes https://github.com/...") their tokens otherwise decide the ranking."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\b\w+://\S+", " ", text)
    return re.sub(r"(?m)^\s*[-*] \[[ xX]\].*$", " ", text)


def iter_files(skip=SKIP_DIRS):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
        for fn in filenames:
            if fn.endswith(".py") and not fn.startswith("test_") and not fn.endswith("_test.py") \
                    and fn not in ("conftest.py", "setup.py", "noxfile.py"):
                yield os.path.join(dirpath, fn)


def units(path):
    """Yield (symbol, start_line, text) for each top-level/class-level def."""
    try:
        src = open(path, encoding="utf-8", errors="replace").read()
        tree = ast.parse(src)
    except (SyntaxError, ValueError, OSError):
        return
    lines = src.split("\n")
    yield ("<module>", 1, " ".join(lines[:40]))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = getattr(node, "end_lineno", node.lineno)
            body = "\n".join(lines[node.lineno - 1:min(end, node.lineno + 200)])
            yield (node.name, node.lineno, node.name + " " + node.name + " " + body)


def main():
    n_show = 8
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "-n":
        n_show = int(args[1])
        args = args[2:]
    # Accept the query as arguments too: models often call loc.py "some words", and in the
    # sandbox stdin is an empty pipe rather than a TTY, so reading it first lost the query.
    text = " ".join(args) if args else ("" if sys.stdin.isatty() else sys.stdin.read())
    if not text.strip():
        print(__doc__)
        sys.exit(2)
    # Docs tasks ("📝 Update docs about ...") change docs_src/ examples that the hidden tests import.
    # Only the title decides: detailed issues often mention docs in passing.
    title = text.strip().split("\n", 1)[0]
    docs_mode = "📝" in title or bool(re.search(r"\bdocs?\b|documentation|tutorial", title, re.I))
    terse = len(text.strip()) < 300
    text = clean_query(text)

    q_tokens = Counter(tokenize(text))
    q_ids = query_identifiers(text)
    # Plain words can name a symbol too ("proxy isatty", "infinite loop in append").
    q_words = {w for w in re.findall(r"\b[a-z_][a-z0-9_]{3,}\b", text) if w not in STOP} if terse else set()
    mentioned_paths = set(re.findall(r"[\w/]+\.py", text))
    frames = set(re.findall(r'File "[^"]*?([\w/]+\.py)", line \d+', text))

    docs, meta = [], []
    for path in iter_files(SKIP_DIRS - {"docs_src"} if docs_mode else SKIP_DIRS):
        rel = os.path.relpath(path, ROOT)
        for sym, line, body in units(path):
            docs.append(Counter(tokenize(body)))
            meta.append((rel, sym, line, body))
    if not docs:
        print("No source files found.")
        return

    N = len(docs)
    avg = sum(sum(d.values()) for d in docs) / N
    df = Counter()
    for d in docs:
        df.update(d.keys())

    def bm25(d):
        dl = sum(d.values())
        s = 0.0
        for t, qf in q_tokens.items():
            f = d.get(t)
            if f:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avg)) * min(qf, 3)
        return s

    file_scores = defaultdict(list)
    sym_scores = []
    for d, (rel, sym, line, body) in zip(docs, meta):
        s = bm25(d)
        if sym in q_ids:
            s += 8.0
        elif sym in q_words:
            s += 4.0
        elif q_ids and any(re.search(rf"\b{re.escape(i)}\b", body) for i in q_ids):
            s += 1.5
        file_scores[rel].append(s)
        sym_scores.append((s, rel, sym, line))

    # Query words that name a file or directory (file_proxy.py for "proxy isatty"),
    # ignoring path words shared by many files such as the package name.
    path_toks = {rel: set(tokenize(rel[:-3].replace("/", " "))) for rel in file_scores}
    path_df = Counter(t for toks in path_toks.values() for t in toks)
    q_set = set(q_tokens)

    ranked = []
    for rel, ss in file_scores.items():
        ss = sorted(ss, reverse=True)
        score = ss[0] + 0.3 * sum(ss[1:3])
        hits = [t for t in path_toks[rel] & q_set if path_df[t] <= max(2, 0.1 * len(path_toks))]
        score += 3.0 * min(len(hits), 2)
        base = os.path.basename(rel)
        if any(rel.endswith(p) or base == os.path.basename(p) for p in mentioned_paths):
            score += 10.0
        if any(rel.endswith(f) for f in frames):
            score += 6.0
        ranked.append((score, rel))
    ranked.sort(reverse=True)

    best_syms = defaultdict(list)
    for s, rel, sym, line in sorted(sym_scores, reverse=True):
        if sym != "<module>" and len(best_syms[rel]) < 3:
            best_syms[rel].append(f"{sym}:{line}")

    print(f"Top candidate files for the issue (of {len(file_scores)} source files):")
    for score, rel in ranked[:n_show]:
        print(f"{score:7.1f}  {rel}   [{', '.join(best_syms[rel])}]")
    if q_ids:
        print("Identifiers from issue:", ", ".join(sorted(q_ids)[:20]))


if __name__ == "__main__":
    main()
