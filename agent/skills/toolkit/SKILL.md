---
name: toolkit
description: Installs /tmp/t/loc.py (rank files for an issue), /tmp/t/edit.py (safe SEARCH/REPLACE edits) and /tmp/t/tests.py (run related tests). Run scripts/install.py once at the start.
---
# toolkit

Run once, first: `run_skill_script(skill_name="toolkit", file_path="scripts/install.py")`.

Then use only `run_command` with a quoted heredoc, so code containing quotes
or backticks is passed safely:

- `python3 /tmp/t/loc.py <<'EOF'` + issue text + `EOF` ranks likely files and symbols.
- `python3 /tmp/t/edit.py FILE <<'EOF'` + SEARCH/REPLACE blocks + `EOF` edits a file.
  It refuses ambiguous or missing matches (and shows the closest lines), and
  restores the file if the edit breaks Python syntax.
- `python3 /tmp/t/tests.py FILE [-k expr]` runs existing tests that use FILE.
