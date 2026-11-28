# Product Requirements Document (PRD): Gemma 4 Offline Developer Agent

**Owner:** Omid Haghverdi

**Product:** Gemma 4 Autonomous Python Issue-Resolution Agent (`31B` Main Track & `E4B` Small-Model Track)

**Status:** Active Iteration (Evaluation & Ablation Complete on `panel24`; Paper Drafted)

**Target Environment:** Offline 4×L4 GPU vLLM Harness (`swegemma 0.2.11` / `adk-submission 0.2.13`) & Consumer Apple Silicon (24 GB M5 Pro) for Local Fine-Tuning

## 1. Problem Statement & Product Vision

Engineering teams and enterprises operating in air-gapped or cost-constrained environments need autonomous coding agents that can diagnose and patch real software defects without relying on frontier cloud APIs.

Under the [Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) constraints, an agent must resolve hidden Python repository issues completely offline using 4-bit quantized Gemma 4 models (`31B` or `E4B`) within a hard 12-hour total runtime ceiling (~120 test tasks) and strict per-task tool/time budgets.

**Product Thesis:** For compact quantized coding models, reliability is primarily bottlenecked by the **agent–computer interface (harness, tool parsing, localization, and budget discipline)** and **long-context training memory**, rather than model weights alone. Every engineering change must target a measured failure bucket and clear a pre-defined evaluation gate.

## 2. Target Users & Operating Constraints

| Persona / Consumer | Primary Need | Key Constraint |
| ----- | ----- | ----- |
| **Offline Automated Grader / CI Pipeline** | Minimal, syntactically valid `git diff` that passes hidden maintainer unit tests | 12 h total run cap (>12 h = zero score); max 3 GB submission; no internet; no parallel LLM calls |
| **Developer / ML Engineer on Consumer Hardware** | Reproducible local evaluation, trace debugging, and 16k-context LoRA fine-tuning without paid cloud GPUs | 24 GB unified memory laptop (~17.8 GB Metal limit) + ~15 real 4×L4 hours/week free Kaggle quota |

### Explicit Non-Goals (Out of Scope)

* Modifying test suites (`test_*.py`, `conftest.py`, `pytest.ini`, `pyproject.toml`, `setup.cfg`) — discarded by grader.

* Paid cloud GPU training or closed-model distillation (winners must release under an OSI license).

* Multi-agent orchestration that fragments the shared per-task time and tool-call budget.

## 3. Functional Requirements & System Design

### FR-1: Parser-Safe Code Editing & Execution

* **Requirement:** Eliminate tool-call rejections caused by Python code (backticks, triple quotes) inside structured JSON tool arguments (measured at 26% failure on `edit_file` and 8% on `write_file` in public traces vs. 0/1,135 on `run_command`).

* **Implementation:** Bundle helper scripts (`loc.py`, `edit.py`, `tests.py`, `attempt.py`) inside an ADK skill (`agent/skills/toolkit/`) installed once to `/tmp/t/`. Route all file modifications through single-argument `run_command` heredocs (`<<'EOF'`) into `edit.py`, which enforces unique `SEARCH/REPLACE` matches and rolls back syntax-breaking edits.

* **Guardrail:** Drop `write_file` after trace analysis revealed 15–20 wasted calls per 24 tasks from sandbox path-traversal rejections on `/tmp`.

### FR-2: Deterministic Single-Call Localization

* **Requirement:** Surface the correct source files and symbols in a single non-LLM call, outperforming the 61% top-5 public grep+BM25 baseline.

* **Implementation:** `loc.py` combines BM25 over function/class bodies, camelCase/snake_case splitting, stemming, path-word scoring, URL stripping, and traceback/identifier extraction while filtering out test and doc paths.

* **Result:** Achieved **56.6% Hit@1**, **82.9% Hit@5**, and **88.4% Hit@10** across all 129 public tasks (`tools/bench_loc.py`).

### FR-3: Budget & Commit Discipline

* **Requirement:** Prevent timeout-induced empty patches (22% of baseline 31B runs) and runaway generation while keeping projected 120-task runtime safely under 10.5 hours (1.5-hour buffer below the 12-hour hard fail).

* **Implementation:** Enforce first source edit by tool call 12, cap thinking budget and output tokens (`configs/sampling.yaml`), check `get_status` at intervals, and submit patches before budget exhaustion.

### FR-4: Consumer-Hardware Fine-Tuning Pipeline (Small-Model Track)

* **Requirement:** Fine-tune Gemma 4 E4B LoRA (`r=16`, 42 layers) on full 16k-token agent trajectories within a 17.8 GB Metal memory ceiling with zero mathematical drift from stock `mlx-lm`.

* **Implementation:** Custom trainer (`tools/mlx_train_lora.py`) combining eager 256-token chunked vocabulary loss, 1,024-query sliding-window blockwise attention (`tools/mlx_chunked_attention.py`), and manual layer-by-layer reverse `mx.vjp` backward pass, plus PEFT export (`tools/mlx_to_peft.py`).

* **Result:** Reduced 16k peak training memory from **138–149 GB (swap) → 12.3 GB** and increased throughput from **~100–180 → ~340 tok/s** with `4e-6` gradient agreement on CPU verification tests.

## 4. Evaluation Framework & Release Gates

Because the 58-task public leaderboard exhibits ~15% per-task flip rate (1 task ≈ 1.7 pp; identical files scoring `0.13` vs. `0.17`), single leaderboard runs cannot validate product changes.

### Controlled Evaluation Protocol

1. **Offline Unit & Soundness Verification:** Verify environment soundness (`gold` passes / `empty` fails on 103/129 public tasks) and validate every `submission.zip` with `adk-submission` before upload.

2. **Stratified Practice Panel (`panel24`):** Evaluate candidate changes on a fixed 24-task panel with automated failure classification (`tools/compare_runs.py`, `tools/failure_report.py`) across six buckets: *Solved*, *Wrong/Partial Fix*, *Wrong File*, *Out of Calls*, *Out of Time*, and *Edits Failed*.

3. **Ship / Stop Gates:**

   * **31B Main Track:** Adopt a configuration only when it improves `panel24` reliability or eliminates a concrete failure bucket without regressing runtime safety.

   * **E4B Adapter Track:** Ship LoRA only if it reaches `>= 7/24` on `panel24` (at least `+3` tasks above the `4/24` base E4B baseline).

### Measured Evaluation Summary

| Experiment / Variant | Track | `panel24` | Public LB | Decision & Rationale |
| ----- | ----- | ----- | ----- | ----- |
| Custom v3 (`4.5 min`, thinking `1024`) | 31B | 12/24 | 0.13 | Time cap too tight (46% hit 4.5 min cap); superseded by v24 budget structure |
| Idris v24 (Apache-2.0 baseline) | 31B | 13/24 | 0.20 | Strongest verified baseline; 3 tasks ran out of calls |
| **`v24-loc` (v24 + `loc.py` toolkit)** | **31B** | **15/24** | Pending | **Adopted:** Best practice score; out-of-calls failures dropped `3 → 0` |
| Base E4B (`v4`) / `e4b-s` | E4B | 4/24 | 0.05 | Small-model baseline; 9/20 failures edited the wrong file |
| E4B two-attempt (`e4b-2try`) | E4B | 5/24 | — | **Not shipped:** Wrong-file errors fell `9 → 5`, but overall gain stayed within noise |
| E4B + MLX LoRA v2 (full & o+MLP) | E4B | 1/24 & 0/24 | — | **Stopped (Nov 3):** Passed local MLX smoke test (`26/26` tool calls) but degraded under vLLM serving |

## 5. Risk Register & Guardrails

| Risk | Observed Evidence | Mitigation / Product Decision |
| ----- | ----- | ----- |
| **Train/Serve Distribution & Stack Shift** | MLX LoRA v2 achieved `26/26` valid tool calls locally on Mac but dropped to `1/24` on Kaggle vLLM (malformed tool syntax + restarts after harness nudges) | Enforced pre-defined `>= 7/24` gate and halted adapter investment to preserve weekly GPU quota |
| **Sandbox Path Restrictions** | `write_file` to `/tmp` rejected 15–20 times per 24 tasks on `v24`/`v24-loc` | Remove `write_file` from allowed toolset; route all scratch scripts via `run_command` |
| **12-Hour Hard Timeout** | 46% of 4.5-min runs hit time cap; 8-min runs risk total-run overrun if overhead spikes | Track per-task median/p95 wall time and maintain 1.5 h safety margin (`<= 10.5 h` projected) |
| **Leaderboard Overfitting / Noise** | Identical submissions swing `±3` tasks on 58-task public split | Select final submissions by mean of repeated LB + `panel24` runs, never single-run peaks |
| **Data & Secret Hygiene** | Competition task data and Kaggle tokens must never be committed publicly | Enforce `.gitignore` for `data/`, `runs/`, and `kaggle.json`; verify zero secrets prior to public release |
