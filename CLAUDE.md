# Gemma 4 Developer Agent (Kaggle) — working notes

Competition: https://www.kaggle.com/competitions/gemma-4-developer-agent
Final deadline 2026-12-02 23:59 UTC. 1 submission/day, 2 final picks.
Kaggle user: `omidhaghverdi` (solo). Full strategy and sources: `docs/PLAN.md`.

## Ground rules
- Ask the user before every competition submission (it uses the daily slot).
- No paid compute. Heavy runs happen in Kaggle notebooks (free quota, ~15 real
  4×L4 hours/week); this repo only orchestrates them with the Kaggle CLI.
- Never commit data, the Kaggle token, or anything under `data/`.
- Code must stay private (competition rules forbid sharing outside the team).

## Layout
- `agent/` — the submission (zip its contents; `agent.yaml` at the root).
  - Only `run_command, read_file, get_status, submit_patch, get_code_neighbors`
    plus the `toolkit` skill. `edit_file`/`write_file` are removed on purpose:
    the gemma4 tool-call parser corrupts their arguments (~25% of calls in
    public traces) while single-argument `run_command` was 0/1135.
  - `skills/toolkit/scripts/install.py` copies `loc.py`, `edit.py`, `tests.py`
    to `/tmp/t/` so the agent calls them through `run_command` heredocs.
- `kaggle/runner.py` — template for practice notebooks (official swegemma
  Evaluator, scorer vLLM settings). `MODE="gold"` checks reference/empty
  patches on CPU; `MODE="agent"` runs the agent on 4×L4.
- `kaggle/gold/`, `kaggle/smoke/` — rendered notebooks + kernel metadata.
- `kaggle/kit/` — metadata for the private dataset `omidhaghverdi/g4-agent-kit`
  (holds a copy of `agent/`). Refresh with:
  `find agent -name __pycache__ -exec rm -rf {} +; rm -rf kaggle/kit/agent && cp -R agent kaggle/kit/agent && kaggle datasets version -p kaggle/kit --dir-mode zip -m "msg"`
- `tools/validate.py` — compiles a submission dir with the official compiler.
- `tools/build_submission.py` — zips `agent/` (no `__pycache__`/`.pyc`; the validator rejects them) to
  `dist/submission.zip` and validates the unzipped copy. Needs `adk_submission` + `google_adk` from the
  wheelhouse dataset (`metric/gemma-4-developer-agent-wheelhouse`) in a venv.
- `tools/bench_loc.py` — Hit@k of `loc.py` against gold-patch files.
- `tools/compare_runs.py runs/a runs/b ...` — per-task resolved matrix + health metrics (no-patch,
  timeouts, early endings, raw tool-call text, probe-script time share, first-edit time).
- `tools/trace_summary.py` — per-task trace stats for one run.

## Harness facts (from HARNESS_README / swegemma 0.2.11 source)
- `submit_patch()` ends the session after that turn; unsubmitted diffs are
  still captured on timeout. So: submit last.
- Skill scripts run from a temp dir via runpy; their args go through the same
  multi-arg parser, hence the install-then-run_command design.
- Budget keys in `eval_config.yaml` → `evaluation:` `max_time_minutes`,
  `max_tool_calls`, `max_turns`, `timeout_seconds`. Container setup is not
  counted in the agent time, but the 12 h total includes it; >12 h = no score.
- Kaggle notebooks use `sandbox="subprocess"` (no Docker).
- Task patches use `--- a/` / `+++ b/` headers (no `diff --git` line).

## Status (2026-10-24)
- v1 31B agent built; compiles with adk-submission 0.2.13.
- Running on Kaggle: `g4-gold-check` (soundness of 129 public tasks) and
  `g4-smoke-31b` (agent on 8 small requests/rich tasks).
- Next: read both results (`kaggle kernels output omidhaghverdi/<name> -p runs/<name>`),
  run the loc benchmark (as a Kaggle CPU notebook so it does not need the
  Mac), fix what the smoke traces show, then the first LB submission.
