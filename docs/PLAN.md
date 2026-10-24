# Gemma 4 Developer Agent Competition: Execution Plan

## Context
The Kaggle competition is "Google – The Gemma 4 Developer Agent Competition". Entrants submit `submission.zip`, which holds `agent.yaml` plus prompts, skills, sub-agents and optional LoRA adapters. It is compiled into a Google ADK agent that fixes hidden Python issues offline on Kaggle 4×L4. The score is the % of tasks whose hidden tests pass, SWE-bench style.

Constraints:
- **Compute:** the user's Mac (M5 Pro, 24 GB RAM, 611 GB free, Docker) plus free Kaggle quota. No paid GPUs.
- **Final slots:** slot 1 = best 31B config (main prizes $37k/$18k/$10k); slot 2 = E4B (the $10k small-model bonus).
- **Team:** solo, account ready.

Goal: ship two `submission.zip` files that top their tracks on the **private** LB by Dec 2.

## Facts the plan is built on (sources: competition pages, read 2026-10-24)
**Format and limits**
- Allowed models: `gemma-4-{31b,12b,e4b,e2b}-it-qat-w4a16-ct`. All agents in a submission must use the same base. Max 3 GB.
- Budget: 12 h for all ~120 test tasks, including setup. A run that goes over 12 h errors the whole submission. Per-task caps are set in `eval_config.yaml`.
- Context is 32k with event compaction.
- No parallel LLM calls ([743964](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743964)). No callbacks are registered.
- Tools: `run_command, read_file, edit_file, write_file, submit_patch, get_status, get_code_neighbors, search_similar_code, get_code_subgraph`, plus skills (`run_skill_script`, `load_skill_resource`).
- 1 submission/day, plus a pending limit: one scoring run at a time, with queues of 14–33 h. 2 final selections.

**Data**
- Public data: 129 tasks from 4 repos (fastapi 67, rich 48, requests 13, httpx 1).
- **The test set comes from *private* repositories.** Public LB has 58 tasks, so 1 task ≈ 1.7 pp.
- In a plain notebook only 52/129 public gold patches pass, because test wheels are missing. Local eval must fix the environment first.

**Where the field stands**
- Top public LB is 0.24, i.e. 14/58.
- A public, untrained notebook ("Budget-Aware Coding Agent v2") scores 0.22, and about 35 teams sit there.
- No one has shown a LoRA gain over base 31B ([750961](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750961), [750713](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750713)).
- Best small-model score was 0.06 (Oct 20).

**Measured failure modes and levers**
1. **Tool-call parser corruption:**
   - 60/234 `edit_file` and 20/255 `write_file` calls were rejected ("mandatory input parameters are not present") when strings contain backticks or `"""`.
   - `run_command` failed 0/1135 times.
   - The model resends the identical bad call, up to 34 times in one run ([747519](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519), [747168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168)).
2. **Repeat loops and timeouts:**
   - 25% of 31B runs hit the 7-min cap.
   - 22% end with an empty patch ([750974](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974)).
3. **Localization:**
   - 35/128 issues contain no code identifier.
   - First identifier-grep hit is right 30% of the time; grep+BM25 puts a gold file in the top 5 61% of the time.
   - Exact symbol seeding plus `get_code_neighbors` reaches the edit site within 2 hops 47.9% of the time.
   - Semantic search with free text returns empty, since embeddings are per-node ([746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250) comments).
4. **Settings:**
   - Thinking ON is critical: 17.8% with it off vs 39.5% with it on.
   - Thought summaries ON: 27% with them off.
   - Thinking budget 2048 ≈ 4096.
   - Temperature 0.4 ≈ 1.0, both ≥ 0.2.
   - Halving tool calls from 50 to 25 cost 14/129 tasks.
5. **Timing on Kaggle 4×L4:**
   - 31B decodes at ~34 tok/s, ~10 s per model call.
   - A 4.5-min cap took ~10 h in total. 5.5 min/task is the safe worst case ([746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)).
6. **Model choice:**
   - 12B solved less than half of what 31B solved and was no faster.
   - E4B is fast (1.8 min/task), but edits the wrong file in 13 of 31 tasks and overwrites whole files.
   - Stronger teachers (DeepSeek V4 Pro, Qwen3.6) beat 31B by only +4–5/124. The ceiling is the harness, not the model.
7. **Noise:** 15% of tasks flip between identical runs. Identical files have scored anywhere from 0.12 to 0.22 on the public LB.
8. **LoRA pitfalls:**
   - Train on dequantized bf16, serve on QAT.
   - Alpha/r scale 2.0 caused degenerate loops; ≤1.0 is safe.
   - Training data must include thinking traces if inference uses thinking.
   - Adapters cost ~24% of KV cache: 36.4k → 27.7k tokens.
9. **Data rules:**
   - Training on Gemma-31B's own outputs is explicitly allowed.
   - Winners must release under an OSI license, so avoid closed-model distillation.

## Strategy (one sentence)
Don't try to out-train a field that can't get LoRA gains with free compute. Instead, **remove the measured failure modes in the harness**: parser-safe editing, a deterministic localization skill, anti-loop and budget discipline, and calibrated time/thinking settings. Then **distill 31B into E4B**, where the bar is 0.06 and LoRA on a 24 GB GPU is feasible.

## Phase 0: Setup (Oct 24–26)
1. The user installs the Kaggle CLI token in `~/.kaggle/`. I download the competition data (~22 GB) and the wheelhouse to the Mac.
2. Read `HARNESS_README.md` and `sample_submission/`. Pin the exact schemas: `agent.yaml`, `eval_config.yaml` fields, skill invocation and args, adapter limits.
3. Build the sandbox image locally with `--platform linux/amd64`, since the wheels such as pydantic-core may be x86-only. Add the missing test wheels.
4. Re-establish "gold passes / empty fails" on as many of the 129 tasks as possible. Target ≥120, following [747168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168).
5. LB anchor: submit the public 0.22 config unchanged once. This measures the scorer and our noise.

## Phase 1: Model-free tools, Mac only (Oct 26–Nov 1)
Build and measure these offline against gold patches, with no LLM needed.

- `skills/localize/scripts/localize.py`: issue text → ranked files and symbols.
  - Signals: identifier/regex extraction, BM25 over files and functions, traceback parsing, test-name hints, and graph-neighbor expansion from exact node ids. Graph JSON ships per task.
  - Metric: Hit@1/5/10 of gold files on the 129 tasks.
  - Ship it only if it beats grep+BM25 at 61% Hit@5.
  - Hold out by repo (e.g. tune on fastapi, test on rich) to mimic private-repo shift.
- `skills/safe_edit/scripts/apply_edit.py`: does an exact-match `old→new` replacement.
  - It reads old/new strings from a file the model wrote with `run_command` heredoc (`cat > /tmp/e.txt <<'EOF'`). Every edit then flows through the single-arg `run_command` path, which failed 0/1135 times.
  - It returns a unified diff and syntax-checks with `python -m py_compile`.
- `skills/verify/scripts/run_tests.py`: finds the relevant existing tests (by module and name), runs them with a timeout, and returns a compact pass/fail summary that saves context.
- **Trace analyzer** (dev tool, not shipped): parses harness logs into a per-task failure taxonomy.
  - Categories: parser reject, repeat loop, timeout, wrong file, no patch, test regression.
  - Every later change must target a measured bucket.

## Phase 2: 31B harness, iterated (Nov 1–Nov 20)
Changes in `agent.yaml` / `prompts/system.md` / `eval_config.yaml`, each tied to a failure bucket:
- **Editing:** the prompt mandates the `safe_edit` / heredoc path whenever text contains backticks or quotes. `write_file` is only for new files.
- **Anti-loop rules:** never repeat an identical call. After 2 failed edits, re-read the file region. Call `get_status` at checkpoints. First source edit by about 50% of the budget. Always leave a patch and call `submit_patch` early, then refine.
- **Fixed workflow:**
  1. `localize` skill.
  2. Read the top-k files.
  3. Reproduce with a minimal script.
  4. Edit.
  5. `run_tests`.
  6. `git diff` review.
  7. Submit.
  (A single agent: sub-agents showed no gain and share one budget.)
- **Calibration grid**, run in order with one variable at a time:
  - thinking budget 2048 vs 4096 (it should be faster at equal quality);
  - per-task cap 4.5 / 5 / 5.5 min;
  - tool calls 40 vs 50;
  - temperature 0.4 vs 1.0.
  - Projected total runtime must be ≤ 10.5 h, a 1.5 h safety margin under the 12 h hard fail.
- **Evaluation protocol** (needed because of noise):
  - Kaggle L4×4 notebooks, internet off, competition-attached.
  - A stratified 30-task panel that covers all 4 repos, run twice.
  - The free weekly quota gives about 3–4 such evals per week.
  - Plus the daily LB submission (58 tasks).
  - **Adopt a change only if it is ≥ +3 tasks on the 2×30 panel AND not negative on LB.**
- **No 31B LoRA**, because there is no free compute for it and no public evidence of gain. Revisit only if a free path appears.

## Phase 3: E4B small-model track (Nov 5–Nov 25)
- **Base config:** the Phase 2 harness, plus E4B-specific constraints:
  - always run `localize` first;
  - `write_file` banned on existing files;
  - mandatory `run_tests` before submit;
  - a larger tool budget, since E4B finishes in about 1.8 min.
- **Distillation data:**
  - Every Phase 2 31B eval run logs full trajectories with thinking.
  - Add the public "Gemma 4 Serving and LoRA Verification Kit" (103 resolved 31B runs with reasoning). Check its license first.
  - Filter: resolved only, shortest per task, no parser-reject or loop steps. Hold out by repo.
- **Training:**
  - LoRA r=16, α=16 (scale 1.0), on q/k/v/o/gate/up/down, assistant-only loss with thinking kept.
  - Train on the bf16 E4B checkpoint, on a single Kaggle L4 (24 GB) or MLX on the Mac.
  - Sweep α ∈ {8, 16} at inference.
- **Ship rule:** ship the LoRA only if it beats the base E4B config on the 2×30 panel. Otherwise ship the prompt-only E4B.

## Phase 4: Selection and freeze (Nov 26–Dec 2)
- Resubmit the top-2 31B and top-2 E4B candidates for repeat LB scores.
- Pick finals by the mean of LB and local panel scores, never by a single best LB. The private split is a different set of 60 tasks, and single runs swing ±3 tasks.
- Final check for each zip:
  - it compiles with `adk-submission`;
  - no symlinks or `../` paths;
  - it is ≤ 3 GB;
  - a dry run of one task end to end in a Kaggle notebook succeeds.

## Optional upside
- **Paper track:** due Nov 12, ≤3000 words, $35k pool, needs a separate signup. A natural topic is our localization-skill and parser-failure findings. Decide by Nov 5.

## Deliverables
- `submission_31b.zip` and `submission_e4b.zip`, each containing:
  - `agent.yaml`, `eval_config.yaml`, `configs/sampling.yaml`, `prompts/system.md`;
  - `skills/{localize,safe_edit,verify}/`;
  - for E4B, optionally `adapters/e4b_lora/`.
- A local repo with the build script, the trace analyzer, the localization benchmark and the experiment log. The OSI-licensed release is required if we win.

## Verification
- Localization Hit@k is reported on held-out repos.
- Gold patches pass and empty patches fail locally on ≥120 tasks.
- Every config change is logged with its 2×30 panel delta and LB delta.
- Runtime projection is ≤ 10.5 h, measured on Kaggle 4×L4.
- Before each Kaggle submission I state what changed and get the user's go-ahead. Submitting is an outward action that uses the daily slot.

## Risks
- The harness schema may restrict skill args. Mitigation: the inline heredoc + python fallback needs no skill.
- amd64 emulation on the Mac is slow. It is only used for tests, not models.
- The Kaggle queue can lose days. Keep at most one pending submission and always have the next config ready.
- Scorer infra failures ("Notebook Threw Exception"). Mitigation: no adapters in early submissions, plus a dry run before each submission.
