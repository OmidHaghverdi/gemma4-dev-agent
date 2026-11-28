# Gemma 4 Developer Agent

An end-to-end, offline autonomous Python coding agent built for the [Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent). This repository combines a parser-safe agent toolkit, deterministic BM25 code localization, a controlled Kaggle evaluation harness (31B vs. E4B), a memory-bounded Apple Silicon MLX LoRA trainer for 16k-token trajectories, and systematic failure-mode analysis.

## Problem Statement

Running an autonomous software-engineering agent offline on consumer hardware or constrained GPU budgets exposes different bottlenecks than frontier cloud models:

- **Hard operational limits:** Agents must fix real Python issues in private repositories offline on 4×L4 GPUs (vLLM, 4-bit QAT Gemma 4 31B or E4B) under a 12-hour total cap (~120 test tasks) and tight per-task time/tool budgets.
- **Structured tool-call fragility:** Public competition traces show 26% of `edit_file` calls (60/234) and 8% of `write_file` calls (20/255) failing argument parsing when carrying Python code with backticks or triple quotes, compared to 0/1,135 failures for single-argument `run_command`.
- **Long-context fine-tuning limits:** Standard `mlx_lm.lora` runs out of memory at 4k tokens on a 24 GB Apple Silicon laptop, while 97% of agent trajectories span up to 16k tokens.

## Architecture

```mermaid
flowchart LR
    Issue[GitHub Issue + Repo] --> Agent[Gemma 4 ADK Agent<br/>agent/agent.yaml]
    Agent -->|1. Install once| Skill[Toolkit Skill<br/>install.py -> /tmp/t/]
    Agent -->|2. Localize via run_command| Loc[loc.py<br/>BM25 + Symbols + Tracebacks]
    Agent -->|3. Edit via quoted heredoc| Edit[edit.py<br/>SEARCH/REPLACE + Syntax Rollback]
    Agent -->|4. Verify| Tests[tests.py<br/>Targeted Test Runner]
    Agent -->|5. Finalize| Submit[submit_patch]

    subgraph Eval & Training Pipeline
        Kaggle[kaggle/<br/>panel24 & LB Runners] --> Analysis[tools/compare_runs.py<br/>tools/failure_report.py]
        Kaggle --> SFT[tools/extract_sft.py<br/>tools/sft_to_mlx.py]
        SFT --> MLX[tools/mlx_train_lora.py<br/>Chunked Vocab + Blockwise Attn + Layer-by-Layer Backward]
        MLX --> PEFT[tools/mlx_to_peft.py<br/>vLLM PEFT Export]
    end
```

## Key Engineering & Product Pillars

### 1. Parser-Safe Tooling (`agent/`)
- Removes brittle multi-argument code-editing calls by routing edits through single-argument `run_command` with quoted heredocs (`<<'EOF'`).
- Installs `loc.py`, `edit.py`, `tests.py`, and `attempt.py` to `/tmp/t/` on the first turn via `agent/skills/toolkit/scripts/install.py`.
- `edit.py` enforces exact `SEARCH/REPLACE` matching, surfaces closest lines on mismatch, and automatically reverts edits that break Python syntax.
- **Measured impact (`panel24`, v1 → v3):** Unparsed raw tool-call messages dropped from `16 → 2 → 0`; no-patch runs dropped from `10 → 8 → 7` per 24 tasks; probe-script time share fell from `42% → 35% → 28%`.

### 2. Deterministic Code Localization (`agent/skills/toolkit/scripts/loc.py`)
- Model-free BM25 ranker over function and class bodies with camelCase/snake_case identifier splitting, light stemming, path-word weighting, URL stripping, and traceback/quoted-identifier matching (excluding tests, docs, and examples).
- Evaluated offline on all 129 public competition tasks via `tools/bench_loc.py`:

| Localizer Version | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|
| Public baseline (first identifier grep) | 30.0% | — | — | — |
| Public baseline (grep + BM25) | — | — | 61.0% | — |
| `loc.py` v1 | 48.8% | 62.0% | 70.5% | 79.8% |
| `loc.py` v2 | 55.8% | 74.4% | 82.2% | 86.8% |
| **`loc.py` v3** | **56.6%** | **76.0%** | **82.9%** | **88.4%** |

### 3. Controlled Evaluation & Failure-Mode Analysis (`kaggle/`, `tools/`)
- Built a fixed 24-task stratified practice panel (`panel24`, drawn from 103 verified sound public tasks) plus automated trace diagnostics (`tools/compare_runs.py`, `tools/trace_summary.py`, `tools/failure_report.py`).
- Quantified evaluation variance (~15% per-task flip rate; identical submissions scoring `0.13` vs. `0.17` on the 58-task public LB) and used task-level failure taxonomies to guide iteration.

| Variant | Base Model | `panel24` Solved | Wrong / Partial Fix | Wrong File | Out of Calls | Out of Time | Public LB |
|---|---|---:|---:|---:|---:|---:|---:|
| Custom v3 (4.5 min, thinking 1024) | Gemma 4 31B | 12/24 | — | — | — | — | 0.13 |
| Idris v24 baseline (Apache-2.0) | Gemma 4 31B | 13/24 | 4 | 3 | 3 | 1 | 0.20 |
| **v24 + `loc.py` (`v24-loc`)** | **Gemma 4 31B** | **15/24** | **3** | **4** | **0** | **2** | Pending |
| Base E4B (`v4`) | Gemma 4 E4B | 4/24 | — | 9 | — | 0 | 0.05 |
| E4B two-attempt (`e4b-2try`) | Gemma 4 E4B | 5/24 | 7 | 5 | — | — | Not submitted |
| E4B + MLX LoRA v2 (full / o+MLP) | Gemma 4 E4B | 1/24 / 0/24 | — | — | — | 12 | Not submitted |

*Key diagnostic finding:* On `v24` and `v24-loc`, `write_file` calls targeting `/tmp` were systematically rejected by the sandbox ("Path traversal escapes workspace root"), wasting 15–20 tool calls per 24 tasks; removing `write_file` eliminates this failure bucket.

### 4. Memory-Bounded 16k LoRA Training on a 24 GB Laptop (`tools/mlx_train_lora.py`)
To distill 31B agent trajectories into Gemma 4 E4B on an Apple M5 Pro (24 GB unified memory, ~17.8 GB Metal cap) without cloud GPU spend, three memory bottlenecks in MLX were isolated and removed while preserving exact gradients (verified on CPU to `4e-6` vs. `mlx-lm` and `1e-5` vs. fused attention at 4k):

1. **Chunked vocabulary loss:** Computes logits over the 262,144-token vocabulary eagerly in 256-token chunks on the trained assistant turn only, using a surrogate backward pass.
2. **Window-aware blockwise attention (`tools/mlx_chunked_attention.py`):** Splits queries into checkpointed 1,024-token blocks and restricts the 35/42 sliding-window layers in E4B to their 512-token key window.
3. **Manual layer-by-layer chunked backward:** Replaces the single MLX autograd graph over KV-shared layers with explicit reverse layer-by-layer `mx.vjp` in 1,024-token chunks, routing KV gradients back to producing layers.

| Trainer (Mac M5 Pro, E4B 4-bit, LoRA r=16, 42 layers) | 4k | 8k | 12k | 16k |
|---|---:|---:|---:|---:|
| `mlx_lm.lora` (stock) | OOM | OOM | — | — |
| + Chunked vocabulary loss | 18.3 GB | — | — | 138–149 GB* |
| + Blockwise sliding-window attention | 13.8 GB | 22.7 GB* | — | 42.5–44.8 GB* |
| **+ Layer-by-layer chunked backward** | **8.4 GB** | **9.6 GB** | **10.9 GB** | **12.3 GB** |

*\*Exceeded the 17.8 GB Metal limit (swapping). Forward-only validation peaks at ~7.1 GB. Throughput at 16k rose from ~100–180 to ~340 tok/s.*

**Documented Negative Result (Train/Serve Gap):** LoRA v2 reduced validation loss from `0.678 → 0.5022` and improved local MLX tool-call reliability (`26/26` valid calls, `0` empty vs. `17/26` for base E4B), but degraded to `1/24` (and `0/24` for o_proj+MLP) when served via vLLM on Kaggle due to malformed tool syntax and prompt-shift restarts after harness nudges. Adapter work was halted based on a pre-defined `>= 7/24` ship gate.

## Repository Structure

- `agent/` — ADK submission (`agent.yaml`, `eval_config.yaml`, `configs/sampling.yaml`, `prompts/system.md`, and `skills/toolkit/`).
- `docs/` — Product Requirements Document (`PRD.md`), strategy and status logs (`PLAN.md`, `STRATEGY.md`, `STATUS.md`), MLX LoRA notes (`MAC_LORA.md`), failure reports (`failure_v24_v24loc.md`), and paper draft (`paper/`).
- `kaggle/` — Kaggle 4×L4 runner template and per-variant evaluation notebooks.
- `third_party/idris_v24/` — Unchanged Apache-2.0 baseline agent bundle with `SOURCE.md` attribution.
- `tools/` — Submission builder/validator (`build_submission.py`, `validate.py`), localizer benchmark (`bench_loc.py`), trace analyzers (`compare_runs.py`, `failure_report.py`, `trace_summary.py`), and MLX LoRA trainer (`mlx_train_lora.py`, `mlx_chunked_attention.py`, `mlx_to_peft.py`, `mlx_tests/`).
- `CLAUDE.md` — Working notes, harness invariants, and operational ground rules.

## Quickstart

- **MLX trainer CPU tests (no Mac required):** See `tools/mlx_tests/README.md` for full setup and gradient-equivalence / memory-profiling test commands (`test_loss2.py`, `test_attn.py`, `prof.py`).
- **Build and validate a submission zip:** Run `tools/build_submission.py` inside a virtual environment with `adk_submission` and `google_adk` from the competition wheelhouse.
- **Compare practice runs and generate failure reports:** Run `tools/compare_runs.py` and `tools/failure_report.py` on downloaded Kaggle `panel24` output directories.
- **Apple Silicon LoRA training:** See `docs/MAC_LORA.md` for end-to-end MLX training, memory probing, and PEFT export steps.

## Attribution & Credits

- **Idris v24 Baseline (`third_party/idris_v24/`):** Derived from Kaggle dataset `muhammedidris28/gemma4-agent-runs` (`agents/v24/`) by Muhammed Idris Bin Yacoob, licensed under Apache License 2.0. See `third_party/idris_v24/SOURCE.md`.
- **Public 31B Trajectories:** SFT conversion pipeline (`tools/convert_kit.py`) supports public resolved trajectories from `dmitriigluzdov/gemma-4-serving-and-lora-verification-kit` (CC BY 4.0, Dmitrii Gluzdov; Budget-Fit config by Wilmer E. Henao).
