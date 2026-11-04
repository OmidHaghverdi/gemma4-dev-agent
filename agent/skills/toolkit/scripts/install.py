"""Copy the toolkit helpers to /tmp/t so they can be called from run_command.

Skill scripts run from a throwaway temp dir and take arguments through the
multi-argument tool-call parser. Installing once lets every later edit and
search go through single-argument run_command calls instead.
"""
import os
import shutil

here = os.path.dirname(os.path.abspath(__file__))
# The subprocess sandbox maps /tmp in shell commands to its own tmp dir and
# exports it as TEST_TMPDIR; Docker sets TEST_TMPDIR=/tmp.
dest = os.path.join(os.environ.get("TEST_TMPDIR") or "/tmp", "t")
os.makedirs(dest, exist_ok=True)
for name in ("edit.py", "loc.py", "tests.py", "attempt.py"):
    shutil.copy(os.path.join(here, name), os.path.join(dest, name))

print("Installed: /tmp/t/loc.py, /tmp/t/edit.py, /tmp/t/tests.py, /tmp/t/attempt.py")
print()
print("Localize:  python3 /tmp/t/loc.py <<'EOF'")
print("           <issue text or keywords>")
print("           EOF")
print("Edit:      python3 /tmp/t/edit.py path/to/file.py <<'EOF'")
print("           <<<<<<< SEARCH")
print("           exact existing lines")
print("           =======")
print("           replacement lines")
print("           >>>>>>> REPLACE")
print("           EOF")
print("Tests:     python3 /tmp/t/tests.py path/to/changed_file.py [-k expr]")
