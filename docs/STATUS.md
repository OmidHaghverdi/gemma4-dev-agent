# Status

## Latest
**2026-10-24 21:32 UTC = 23:32 Rome** (cloud session, branch `main-vfhxfs`). Times here are UTC; the user is in Rome (UTC+2, UTC+1 from 25 Oct).
- Merged the worker branch (toolkit sandbox-path fix, sound task list, render.py).
- loc bench v1: **Hit@5 70.5%** (fastapi 70.1, rich 62.5, Hit@1 48.8) > 61% bar, so loc.py ships.
  Caveat: in-sample repos, query included hints_text.
- loc.py fixes (commit after d51c5ee): strip URLs/HTML comments/checkboxes from the query
  (terse rich PR titles + github URL ranked unicode tables first), light stemming, path-word
  bonus, and split_ident no longer drops sub-words when one part is a stopword (FileProxy lost "proxy").
- Panel notebook ready: `kaggle/panel/` (12 sound tasks: rich 3278 3471 3944 4077 3894 3521,
  fastapi 14492 9425 13920 14301 11194 14873), ~1.5 GPU h. NOT launched yet.
- Running on Kaggle: `g4-bench-loc` v2 (new loc.py), `g4-gold-check` v2, `g4-smoke-31b` (old toolkit).
- Next step, exactly: `kaggle kernels output omidhaghverdi/<name> -p runs/<name>` for the three;
  failure table from smoke traces; refresh the `g4-agent-kit` dataset (see CLAUDE.md) so the panel
  uses the fixed toolkit; `kaggle kernels push -p kaggle/panel`.

## Results

### Gold / empty soundness (g4-gold-check v1, subprocess sandbox, CPU)
| repo | tasks | gold passes | empty passes | sound |
|---|---|---|---|---|
| rich | 48 | 43 | 0 | 43 |
| fastapi | 67 | 31 | 2 | 29 |
| requests | 13 | 1 | 1 | 0 |
| httpx | 1 | 0 | 0 | 0 |
| **all** | 129 | 75 | 3 | **72** |

Wall time 19.6 min at concurrency 4. Gold failures show no harness error, so pytest itself failed; v1 saved no test
output (runner bug), so v2 re-runs them to find out why.

## Changes and why
1. **Toolkit paths in the subprocess sandbox** (`agent/skills/toolkit/scripts/*`).
   - The subprocess sandbox rewrites `/tmp` and `/workspace` only inside shell command strings.
   - `install.py` ran Python that wrote to the host's `/tmp/t`, while `run_command "python3 /tmp/t/edit.py"` looked in the sandbox's tmp.
   - The helpers also read the host's `/workspace`.
   - Now `install.py` uses `TEST_TMPDIR` (set to `/tmp` by Docker and to the sandbox tmp by subprocess), and the helpers walk up from the cwd to the repo's `.git`.
   - Docker behaviour is unchanged. We don't know which sandbox the scorer uses, so the fix matters there too.
2. `kaggle/runner.py` now calls `append_task_result`, so `results/<label>/{patches,test_outputs,task_results.jsonl}` exist.
3. `tools/render.py` renders the notebook scripts; `kaggle/bench/` is the loc benchmark notebook.
