# Paper outline (Gemma 4 Developer Agent, paper track; due Nov 12, submit Nov 11)

Kaggle Writeup, max 3,000 words. Judged 0-5 each, equal weight: Novelty, Quality (generality),
Relevance, Verifiability, Clarity. Required parts: title + subtitle, abstract, introduction,
methods and experiments, related work and citations. Optional: public notebook (code), PDF link.

**Rule for this paper:** describe findings and measurements; publish only general tools (MLX
trainer + tests, loc benchmark). The submission agent stays private until Dec 2.
Every number below carries its source; (pub) = public traces/discussions, credit them.

## Title (draft)
Small agents, small machines: measuring what limits Gemma 4 developer agents, and training one on a laptop

## Abstract (~150 words, write last)

## 1. Introduction (~300)
- Theme of the competition: an offline agent on consumer hardware.
- Claim: for small Gemma 4 agents the limits are mostly in the harness and the training memory,
  not the model; we measure four of them and remove three.
- Contributions list (one line each, matching sections 3-6).

## 2. Setup (~250)
- Harness (swegemma 0.2.11/adk-submission 0.2.13), tools, budgets, 4xL4 vLLM, 12 h limit.
- Data: 129 public tasks (4 repos), soundness check (103 sound with test deps installed; 72 without), panel24.
- Metric and its noise (-> section 7).

## 3. Tool-call argument corruption and a parser-safe tool design (~400)
- (pub) edit_file 60/234 (26%) and write_file 20/255 (8%) calls rejected when strings hold backticks or `"""`;
  run_command 0/1135. [cite the discussion threads]
- Design: single-argument run_command + installed scripts (edit.py reads old/new text from a heredoc
  file); skill scripts installed to /tmp because skill args go through the same multi-arg parser.
- Ours: raw tool-call text in model output 16 -> 2 -> 0 messages over v1-v3 (panel24, 3 runs).
- TODO: count rejected calls in our runs (expect 0) with tools/trace_summary.py.

## 4. Deterministic localisation (~400)
- loc.py: BM25 over files with stemming, path words, URL stripping, identifier splitting.
- Hit@1/3/5/10 on 129 tasks: v1 48.8/62.0/70.5/79.8 -> v2 55.8/74.4/82.2/86.8 -> v3 56.6/76.0/82.9/88.4
  (tools/bench_loc.py). In-sample repos: say so, or add a hold-out by repo.
- (pub) baseline: first identifier grep right 30%; grep+BM25 top-5 61%.
- Finding: once localised, the agent opened the gold file within ~15 s in 26 of 31 no-patch runs:
  the bottleneck moves from finding to committing (-> budget section).
- Small-model failure: E4B passed queries as arguments, sandbox stdin empty -> argument mode; 0
  failures after (panel24 v1 vs v2). TODO: STATUS has both 28/44 and 16/28 failed: re-derive or drop.

## 5. Budget and commit behaviour (~350)
- Time-cap projection table (STATUS): 46% of runs hit the 4.5 min cap; scorer overhead ~57 s/task.
- No-patch runs 10/8/7 per 24 over prompt versions; probe-script time share 42/35/28%. Only v1-v3:
  later configs rose again (t1024 33%, cap5 36%), so do not call it a trend.
- Calls rarely bind for us: median 15.5-21 per run at a 50-call budget; 1-6 of 24 runs exceed 28.
- Thinking budget 2048 vs 1024: same 12/24, 243 vs 223 s/task.
- TODO: tool-call budget experiment (28 calls; LB 57816215 anchor and our b28 variant).

## 6. Training a Gemma 4 E4B LoRA on a 24 GB laptop (~600, the core novelty)
- Problem: mlx-lm OOM at 4k; three memory costs, each measured and removed, same gradients:
  1. full-vocabulary logits (262k) -> chunked head on the trained turn + surrogate backward
     (13.0 -> 1.7 GB at 2k, tiny model with real vocab);
  2. fused attention gradient (L x L) -> blockwise, sliding-window aware (138-149 GB -> 42-45 GB at 16k);
  3. one autograd graph over KV-shared layers keeps ~16x each layer's input -> manual layer-by-layer
     backward in token chunks, KV gradients routed to the producing layer (42-45 -> 12.3 GB at 16k).
- Table (Mac, measured; 340 tok/s now vs ~100-180 before):
| trainer (Mac, E4B 4-bit, LoRA r16 all 42 layers) | 4k | 8k | 12k | 16k |
|---|---|---|---|---|
| mlx_lm.lora (full-vocabulary loss) | OOM | OOM | | |
| + vocab-chunked loss (fused attention, one graph) | 18.3 | | | 138-149 (swap) |
| + blockwise attention (one graph) | 13.8 | 22.7 (swap) | | 42.5-44.8 (swap) |
| + layer-by-layer chunked backward (now) | **8.4** | **9.6** | **10.9** | **12.3** |
GB, peak over 3 training steps on the longest examples <= length (validation alone ~7.1 GB, i.e.
mostly the model). Same first-step loss at 4k (0.5420 / 0.5411 / 0.5410): same math. Oct 31 runs:
tools/mlx_tests/mac_ablation.sh -> runs/ablation (Mac). No example is <= 2k tokens, so 2k gave nothing.
- Verification: test_loss2 (4e-6 vs mlx-lm), test_attn (1e-5 vs fused at 4k).
- Training run: 981 examples, val 0.678 -> 0.515, second epoch overfits. Fallback (o_proj+MLP, 1,000 steps): best
  0.5122 vs 0.5152 with q/k/v: tied within noise.
- Generality: applies to any MLX model with KV sharing / sliding windows (Gemma 3n, Gemma 4).
- TODO: Kaggle panel24 result with the adapter (GPU reset), and the vLLM q-only LoRA question.

## 7. How much evidence a claimed gain needs (~300)
- Per-task flip rate ~25% between panel24 v1 and v2; union/both 14/8 of 24. These were NOT identical
  runs (v2 changed the run_command wording) and we have no identical repeat yet. Need one: base E4B
  panel24 rerun, which also gives the adapter a same-day baseline. PLAN's ~15% is a public figure.
- (pub) identical files 0.12-0.22 on the public LB; 58 tasks, 1 task = 1.7 points.
- Leaderboard shape Oct 30: 4,221 teams, 0.20 (246 teams), 0.18 (618): most rank gaps are noise.
- Recommendation: report repeated runs or task-level unions, not single scores.

## 8. Related work (~200)
SWE-bench, SWE-agent (agent-computer interface), Agentless (localise-then-repair), BM25 retrieval
for localisation, LoRA/QLoRA, gradient checkpointing (Chen et al. 2016), FlashAttention-style
blockwise attention, MLX. TODO: exact citations.

## 9. Limitations and conclusion (~150)
In-sample public repos, small panels, one training run.

## Asset checklist
- [ ] pitch for a named prize: Best Paper $15k, Best New Resource $10k (the laptop trainer fits),
      Best New Application $10k
- [ ] shared code goes on Kaggle (notebook or the competition forum) and counts as OSI-licensed
      (General Rules 6b)
- [ ] no Competition Data or task text in the paper or the notebook (rule 4b)
- [x] user joins the paper-track competition (done Oct 30)
- [ ] public notebook: MLX trainer + tests only (loc.py is part of the agent); attach nothing private
- [ ] figures: memory vs length (3 bars per length), Hit@k, flip-rate chart
- [ ] numbers frozen Nov 8; draft Nov 9; user review Nov 10; submit Nov 11
