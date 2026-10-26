"""Build submission.zip from agent/ (agent.yaml at the zip root), skipping caches,
then unpack it to a temp dir and compile that copy with tools/validate.py.

usage: python tools/build_submission.py [OUT.zip] [--variant 31b|e4b]   (default: dist/submission.zip, 31b)
Run with a Python that has adk_submission installed (wheel in the competition wheelhouse).
"""
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
args = sys.argv[1:]
VARIANT = "31b"
if "--variant" in args:
    k = args.index("--variant")
    VARIANT = args[k + 1]
    del args[k:k + 2]
OUT = args[0] if args else os.path.join(ROOT, "dist", "submission.zip" if VARIANT == "31b" else f"submission_{VARIANT}.zip")
_tmp_src = tempfile.TemporaryDirectory()
SRC = os.path.join(_tmp_src.name, "agent")
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_variant.py"), VARIANT, SRC], check=True)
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

with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(OUT) as z:
        z.extractall(td)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "validate.py"), td], env=env)
sys.exit(r.returncode)
