# Status

## Latest
**2026-10-24 21:30 UTC**
- Gold check v1 done: **72/129 sound** (rich 43, fastapi 29, requests 0, httpx 0) → `kaggle/sound_tasks.json`.
- Found and fixed a toolkit bug: in the subprocess sandbox `/tmp/t` and `/workspace` paths did not resolve (details below).
- Fixed `kaggle/runner.py`: it never saved patches / test outputs.
- Running on Kaggle:
  - `g4-smoke-31b` (GPU, v1, started earlier today, still running; built with the *old* toolkit, so expect toolkit failures);
  - `g4-bench-loc` v1 (CPU, loc.py Hit@k, ~30 min);
  - `g4-gold-check` v2 (CPU, gold/empty re-run of the 57 unsound tasks with test outputs saved, ~15 min).
- Next: collect smoke traces → failure table; read the bench; diagnose the unsound tasks.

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
