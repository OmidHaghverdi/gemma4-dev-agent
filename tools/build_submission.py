"""Build submission.zip from agent/ (agent.yaml at the zip root), skipping caches,
then unpack it to a temp dir and compile that copy with tools/validate.py.
Also runs the PLAN phase-4 zip checks (no symlinks or ../ or absolute paths, <= 3 GB) and
writes OUT.manifest.txt (sha256, git commit, dirty flag, per-file sha256) to tie an LB entry to code.

usage: python tools/build_submission.py [OUT.zip] [--variant 31b|e4b] [--adapter PEFT_DIR]
       (default: dist/submission.zip, 31b; --adapter adds adapters/<name>/ and `adapter:` to agent.yaml)
Run with a Python that has adk_submission installed (wheel in the competition wheelhouse).
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
args = sys.argv[1:]
VARIANT = "31b"
ADAPTER = []
if "--adapter" in args:
    k = args.index("--adapter")
    ADAPTER = ["--adapter", args[k + 1]]
    del args[k:k + 2]
if "--variant" in args:
    k = args.index("--variant")
    VARIANT = args[k + 1]
    del args[k:k + 2]
OUT = args[0] if args else os.path.join(ROOT, "dist", "submission.zip" if VARIANT == "31b" else f"submission_{VARIANT}.zip")
_tmp_src = tempfile.TemporaryDirectory()
SRC = os.path.join(_tmp_src.name, "agent")
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_variant.py"), VARIANT, SRC, *ADAPTER],
               check=True)
SKIP_DIRS = {"__pycache__", ".pytest_cache"}

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
names = []
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.endswith(".pyc") or fn == ".DS_Store":
                continue
            path = os.path.join(dirpath, fn)
            arc = os.path.relpath(path, SRC)
            z.write(path, arc)
            names.append(arc)
print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes, {len(names)} files)")
for n in names:
    print("  " + n)

problems = []
with zipfile.ZipFile(OUT) as z:
    for info in z.infolist():
        if info.filename.startswith("/") or ".." in info.filename.split("/"):
            problems.append(f"unsafe path: {info.filename}")
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            problems.append(f"symlink: {info.filename}")
if os.path.getsize(OUT) > 3 * 1024 ** 3:
    problems.append("zip larger than 3 GB")
if problems:
    sys.exit("zip checks failed:\n  " + "\n  ".join(problems))


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


digest = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
with open(OUT + ".manifest.txt", "w") as m:
    m.write(f"zip {os.path.basename(OUT)} sha256 {digest}\nvariant {VARIANT}\n"
            f"commit {git('rev-parse', '--short', 'HEAD')} dirty {bool(git('status', '--porcelain', 'agent', 'tools'))}\n")
    with zipfile.ZipFile(OUT) as z:
        for n in sorted(z.namelist()):
            m.write(f"{hashlib.sha256(z.read(n)).hexdigest()[:16]}  {n}\n")
print(f"zip checks OK; sha256 {digest[:16]}...; manifest {OUT}.manifest.txt")

with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(OUT) as z:
        z.extractall(td)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "validate.py"), td], env=env)
sys.exit(r.returncode)
