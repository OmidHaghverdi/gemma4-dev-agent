# Status

## Latest
**2026-11-14 - full re-study (rules, HARNESS_README, our runs, public work since Nov 5). No GPU used.**
- **58022622 v24-loc-nw: 0.13.** v24 0.20, v24-loc 0.18: our tool changes do not beat plain v24.
- **LB**: 5,733 teams; 0.29 x1 (unchanged since Oct 29), 0.24 x13, 0.22 x93, 0.20 x491. We are rank 379 (0.20).
  Idris's own later versions scored 0.15-0.17 (v25, v27 with his self-trained LoRA, v30, v35); his 0.24 was one
  draw. The field's true level is ~0.18-0.20; the 0.22-0.24 rows are lucky draws of public configs.
- **Adapter failure re-diagnosed from the Kaggle traces (it is not a vLLM problem).** With LoRA v2 the tool
  calls are well-formed (766 run_command, 482 read_file; 15 raw). Two behaviour bugs from our data:
  (1) it never ends a turn: after a successful submit_patch it calls submit_patch/get_status until the cap
  (327 submit_patch calls in 24 tasks) - `tool_steps_only` removed every final text turn from training;
  (2) it explores without editing (43 edit.py calls vs 98 for base E4B; 18/24 no patch).
  The Mac check only tested single steps, so it passed. The paper's "healthy under MLX, fails under vLLM"
  wording is wrong: healthy on single steps, fails closed-loop.
- Public evidence on LoRA since then: Idris trained 31B adapters (SWE-smith, SWE-rebench, self-training on
  366 practice tasks): held-out 35% with and without (v27 vs v24), LB 0.15. Three teams, no gain.
- **Rules re-read**: models 31B/12B/E4B/E2B only, one per submission; `agent_class` may be SequentialAgent,
  ParallelAgent, LoopAgent (HARNESS_README 2.3); external public data allowed; paper deadline Nov 12 passed.
- **Parallel attempts + plurality vote, simulated on our saved patches** (`tools/vote_sim.py`):
  31B 3 runs: single mean 13.3/24 -> vote 16.2/24. E4B 4 runs: 4.0 -> 4.4-4.9 (its correct patches do not
  agree with each other). 31B cannot afford it: 12 h / ~120 tasks = ~300 s per task and v24 already uses 256 s.
- Idris v31 = v24 with 40 tool calls: 50% vs 35% on his 66 held-out practice tasks, but his four 40-call LB
  submissions average 0.16. Unclear; not adopted.

**2026-11-05 19:45 UTC - e4b-mx (scaffold study's max setup): 4/24 = base E4B. Below the 7/24 bar: E4B work stopped.**
- Solved fastapi 9425 14301 14458, rich 3905: the same tasks plain E4B solves. wrong file 8, wrong/partial
  fix 6, edits failed 4, breaks code 1, never edited 1. Mean 89 s/task (of 6 min); 35.7 min wall, ~1.2 h GPU.
- Extra tools barely used (analyzer 1 call, code-graph 3 in 24 tasks), as in the study. The study's +5 points
  (llama.cpp, 104 tasks) does not show on our panel; E4B stays at ~4/24 across 6 recipes.
- Decision (agreed with the user): no more E4B GPU work; small-model entry = best existing E4B zip.

**2026-11-05 19:03 UTC - g4-panel24-e4bmx pushed (E4B + the scaffold study's max setup, ~1 h real GPU)**
- Variant e4b-mx = third_party/scaffold_max (mobius-style/gemma4-scaffold-capacity v1.0.5, Apache-2.0):
  nine-rule prompt, 3 code-graph tools, the sample's analyzer sub-agent (E4B), temp 1.0, thinking 4096,
  output 16384, 6 min / 50 calls / 150 s. Study: E4B 10.0 -> 15.4% (CI +2.3..+8.8). Validated.
- Bar (user-agreed): >= 7/24 on panel24 (base E4B 4/24) -> ask to submit; else stop E4B work.

**2026-11-05 12:23 UTC - 57996882 v24-loc: public 0.18 (v24 alone: 0.20); 58022622 v24-loc-nw submitted (user-approved)**
- 0.18 vs 0.20 is ~1 task of 58: inside the noise (same zip 0.13/0.17). Practice panel said 15 vs 13: also noise.
  So loc.py neither helps nor hurts 31B measurably. v24-loc-nw (no write_file) is scoring.
- Paper: full draft (abstract + sections 1-8), 2,849 words; numbers freeze Nov 8.

**2026-11-05 ~06:30 UTC - E4B two-attempts: 5/24 vs base 4/24 (below the >= 7 bar, not submitted)**
- e4b-2try: solved 5, wrong/partial fix 7, wrong file 5 (base 9), edits failed 5, never edited 1, breaks code 1.
  Fewer wrong-file failures, but they turn into wrong fixes: no clear gain; within noise.
- Watcher running: submits v24-loc-nw (user-approved Nov 5) once 57996882 v24-loc is scored.

**2026-11-05 05:20 UTC - failure report: 0.24 bundle vs v24-loc on panel24 (full table: docs/failure_v24_v24loc.md)**
| run | solved | wrong/partial fix | wrong file | out of calls | out of time |
|---|---|---|---|---|---|
| v24 (Idris, LB 0.20) | **13/24** | 4 | 3 | 3 | 1 |
| v24-loc (LB pending) | **15/24** | 3 | 4 | 0 | 2 |
Best panel24 results so far (our v3: 12). +2 is within noise, but v24-loc's out-of-calls dropped 3 -> 0.
Fixable, by mechanism:
- **write_file to /tmp is always rejected** ("Path traversal ... escapes workspace root"): 15 (v24) / 20 (v24-loc)
  wasted calls per 24 tasks, the model's scratch scripts never get written. v24's prompt says scratch goes
  through run_command, the model uses write_file anyway. Fix: drop write_file (new files via run_command).
- out of calls (v24: 3 tasks hit 28 while editing): the wasted write_file calls are part of it.
- wrong file (3-4): one or two tasks per run; loc.py helps some, not all.
- wrong/partial fix and out of time (5-6): model capability under the 8 min cap; no cheap fix.
- edit_file itself was healthy for 31B: 35/38 and 49/50 ok (the 26% rejection is a public-trace figure).
- The overnight check-ins did not fire (third time); results collected by hand at 05:10 UTC.
  g4-panel24-e4b2try pushed 05:07 UTC.

**2026-11-04 19:45 UTC - 57996882 v24-loc submitted (user-approved).** The scorer returns only a score:
per-task tracking is possible on practice runs (panel24 traces), not inside a leaderboard submission.

**2026-11-04 19:45 UTC - both E4B entries 0.05; v24-loc built**
- 57959936 e4b-s (our E4B agent + v24 sampling): **0.05**, same as v24-on-E4B (57920858). Small-model
  leader 0.10. E4B solves ~3/58 on the hidden repos with either recipe (practice panel: 4/24).
- Built + validated `dist/submission_v24-loc.zip` (variant v24-loc): Idris v24 (0.20 for us) + our toolkit
  skill; one install call, then loc.py replaces v24's single git grep; v24's edit tools, sampling and
  budget unchanged. Waits for the user's yes (today's slot open until 00:00 UTC).
- Not done Nov 4 (session idle, check-ins did not fire): adapter replay script.

**2026-11-03 20:35 UTC - e4b-s submitted; adapter diagnosis plan**
- **57959936**: e4b-s (our E4B agent: toolkit + E4B prompt + v24 sampling), user-approved.
- vLLM 0.19.1 source read (wheelhouse): Gemma4 LoRA mapping `model.language_model.` -> `language_model.model.`,
  packed qkv_proj / gate_up_proj, KV-shared layers keep qkv_proj; scale = alpha/r = 1. Our PEFT keys map
  correctly, and the o+MLP adapter (no qkv) failed the same way -> export/packing unlikely the cause.
- Leading hypothesis: serving-prompt shift. The adapter restarts with "First I install the toolkit" after
  every harness nudge ("Please continue your work..."), which is not in the training data; the harness's
  tool declarations and history layout may differ from our training render too. Next (free, Mac):
  replay a real Kaggle conversation (as served, nudges included) through MLX + adapter; if it breaks
  there, rebuild the SFT data in the harness's exact format and retrain once.

**2026-11-03 20:30 UTC - adapters stopped; first small-model LB score**
- Fallback LoRA v2 (o+MLP) panel24: **0/24** (base 4/24; LoRA v2 1/24): no patch 18, cap timeouts 12.
  Both fixed adapters pass the Mac check (0 empty, 24-26/26 tool calls) and fail on vLLM. As agreed
  (Nov 2): **adapter work stops**. Finding for the paper: MLX-trained LoRA that is healthy under MLX
  degrades the agent when served by vLLM on the w4a16 weights (cause not isolated).
- 57920858 v24 recipe on E4B: **0.05** (~3/58). Small-model leader 0.10 (Oct 29). Next small-model
  candidate: e4b-s (our E4B agent: toolkit + E4B prompt + v24 sampling), then plain e4b.
- GPU this week: ~2 h real.

**2026-11-03 ~17:55 UTC - last adapter try launched: fallback v2 (o_proj + MLP, fixed data)**
- Mac: best val **0.5066**; adapter_smoke 24/26 tool calls, **0 empty**. PEFT: 168 pairs, 116.6 MB, in the kit
  (agent_e4b_lora, Nov 3). `g4-panel24-e4b-lora` v3 running (~1 h GPU). Keep only at >= 7/24 (base 4/24).
  If it also fails on vLLM: stop adapter work (decision agreed with the user Nov 2).

**2026-11-02 20:35 UTC - first small-model entry submitted**
- **57920858**: v24 recipe on E4B (dist/submission_v24-e4b.zip; Idris v24, model swapped), user-approved.
  Small-model board leader: 0.10 (Oct 29). Next in queue: e4b-s (our E4B agent + v24 sampling).

**2026-11-02 19:20 UTC - v24 scored 0.20 (our best); LoRA v2 still fails on Kaggle**
- 57867643 Idris v24 unchanged: **0.20** (author 0.24; anchor 0.17; ours 0.13). Best entry so far.
- LoRA v2 panel24: **1/24** (base 4/24, v1 0/24): no patch 18, cap timeouts 12, raw tool-call text
  in 15 messages. On vLLM it writes calls in a wrong syntax (`call:get_code_neighbors(node=..., ...)`
  instead of `{key:<|"|>...<|"|>}`), so the parser misses them, and it restarts with "First I install
  the toolkit." after every nudge. On the Mac (MLX) the same adapter gives 26/26 well-formed calls,
  so the gap is between MLX training and vLLM serving: how vLLM applies the LoRA (packed qkv /
  gate_up, q-only on KV-shared layers) or the base weights (MLX 4-bit QAT vs served w4a16).
- GPU this week: ~1 h real (v2 run).

**2026-11-02 ~06:35 UTC - LoRA v2 passes the Mac check; panel24 run launched**
- LoRA v2 (tool-call steps only, 900 iters): best val **0.5022** (v1 0.5152). adapter_smoke (30 held-out):
  tool call when expected **26/26** (base 17/26, v1 21/26), empty **0** (v1 4); on the 4 final-text
  references it makes a tool call (right for this harness).
- Exported (258 pairs, 139.6 MB) into the kit (agent_e4b_lora, dated Nov 2). `g4-panel24-e4b-lora` v2
  running (~1 h GPU). Baseline: base E4B 4/24 (Oct 31, same settings). Keep only at >= 7/24.

**2026-11-01 ~20:00 UTC - cause of the silent adapter found; LoRA v2 config**
- target_check on the Mac: 7/981 train (4/172 valid) targets render as a bare `<turn|>` (final
  summaries with empty content; the template drops their reasoning) -> the adapter learned to stop
  at once. Also 74 train examples are final text replies, which in the harness can only end a task.
- Fix: `tool_steps_only: true` (default) + targets < 9 tokens dropped in load_split; new run writes
  adapters/e4b_lora_v2 (900 iters ~ 1 epoch over ~907 tool-call steps). Tested on CPU (skips counted,
  test_loss2 still 4.6e-6). Plan: train overnight on the Mac, then adapter_smoke --summary (target:
  0 empty, tool calls >= base), and only then one panel24 GPU run.

**2026-11-01 ~19:40 UTC - adapter diagnosis on the Mac (adapter_smoke --summary, 30 held-out steps)**
| model | ref tool_call -> tool_call | empty outputs |
|---|---|---|
| base E4B | 17/26 (9 -> text, mostly long thinking cut at 300 tokens) | 0/30 |
| LoRA v1 (q/k/v/o + MLP) | 21/26 | 4/30 |
| fallback (o + MLP) | 22/26 | 5/30 |
The adapters learned the step format but go silent ~15% of the time; in the harness one empty reply
stalls the task (Kaggle: 0/24, zero tokens from task 13 on). Both adapters do it -> data/training,
not the PEFT export. Next: tools/mlx_tests/target_check.py on the Mac (empty-rendering targets?).

**2026-11-01 09:41 UTC - anchor scored; Idris v24 submitted**
- Anchor 57816215 (public "LB 0.24" notebook, unchanged): **0.17** (its author's own row: 0.18).
  Ours v3 0.13. So a ~2-task gap, within noise of one draw each (same zip has scored 0.13 and 0.17).
- **57867643**: Idris v24 unchanged (dist/submission_idris_v24.zip, sha256 12fa9f12...), user-approved Oct 31.
  The Oct 31 auto-submit did not fire (session restart). Note: the upload file must be named
  exactly `submission.zip` (400 FAILED_PRECONDITION otherwise): copy dist/*.zip to <dir>/submission.zip.
- Running on the Mac: adapter_smoke --summary (30 held-out steps: base vs LoRA v1 vs o+MLP fallback).

**2026-10-31 09:10 UTC - E4B adapter test: adapter breaks the agent**
| run (panel24, same day, same settings) | resolved | no patch | cap timeouts | median first edit |
|---|---|---|---|---|
| base E4B (g4-panel24-e4b v4) | **4/24** | 5 | 0 | 49 s |
| E4B + LoRA v1 (g4-panel24-e4b-lora v1) | **0/24** | 23 | 13 | 156 s |
- vLLM loaded the adapter (behaviour changed, no load error), so the q-only-LoRA risk did not bite.
- But tool use degrades: run_skill_script without skill_name (the training data has it), repeated
  identical greps, budget exhaustion (80 calls), then from task 13 on zero completion tokens for the
  whole 4.5 min (degenerate generation). Do not submit it.
- Base E4B 4/24 here vs 3/24 (v3): consistent. Adapter path: diagnose on the Mac for free
  (MAC_LORA step 6, skipped so far: generate one step with the adapter and check the tool-call format;
  suspects: chat-template/tool-format mismatch between MLX training and vLLM serving, the
  MLX-QAT vs w4a16 weights, or the PEFT export scale). No more GPU on adapters until that passes.
- GPU used: ~2 h real. Anchor 57816215 still PENDING (submitted 12.9 h ago).

**2026-10-31 ~06:00 UTC - next LB submission approved: Idris v24 unchanged**
- User chose (a): submit MUHAMMED IDRIS's v24 bundle (LB 0.24, apache-2.0, dataset
  muhammedidris28/gemma4-agent-runs agents/v24, 4 files) as published. Built `dist/submission_idris_v24.zip`
  (2,404 bytes, sha256 12fa9f12bce50cca...; file hashes agent 6ad913b0, sampling 63005688, eval 916cf6cb,
  prompt 7163e664), official validator OK. Goes in automatically when anchor 57816215 finishes scoring.

**2026-10-31 ~05:40 UTC - GPU quota reset; E4B adapter test launched (user approved)**
- `g4-panel24-e4b-lora` v1 (agent_e4b_lora = E4B + LoRA q/k/v/o/MLP, best val 0.515) RUNNING, and
  `g4-panel24-e4b` v4 (base E4B, same-day baseline and first identical repeat) QUEUED. ~1 h each.
- Keep the adapter only at +3 tasks or more over the base. If vLLM rejects the adapter (q-only LoRA on
  KV-shared layers), use the fallback (o_proj + MLP, adapters/e4b_lora_omlp_peft on the Mac).

**2026-10-31 morning - overnight Mac results**
- Fallback LoRA (o_proj + MLP only, 1,000 steps): best val **0.5122** vs 0.5152 with q/k/v: tied.
  Exported to PEFT: adapters/e4b_lora_omlp_peft/e4b_lora (168 pairs, 116.6 MB; Mac only, not in the kit).
- Memory ablation at 4k (peak, GB): vocab fix only 18.3 -> + blockwise attention 13.8 -> + layer-by-layer
  8.4; same first-step loss. Current 8k/12k/16k: 9.6/10.9/12.3. Table in MAC_LORA.md and paper OUTLINE s6.
  2k probes empty (no example <= 2k tokens); mlx_lm.lora at 2k truncated and logged nan: not a baseline.
- Anchor 57816215 still PENDING at 05:19 UTC.

**2026-10-30 ~21:40 UTC - plan agreed: paper track + daily submissions (docs/STRATEGY.md)**
- User said go for both. Paper outline: docs/paper/OUTLINE.md (submit Nov 11).
- Next LB candidate built and validated (adk-submission 0.2.13, in the cloud with the wheelhouse):
  `dist/submission_b28.zip` = agent/ + variant `31b-b28` (28 tool calls, 5.5 min, 240 s timeout;
  thinking 1024 as current agent/). sha256 cb395a8678053d8a... Waits for 57816215 to finish scoring
  and for the user's yes.
- Changed next candidate (Mac review, Oct 30 22:00 UTC): **base E4B first** (`dist/submission_e4b.zip`,
  validated, sha256 fa0bf06869e0b9d1...; 4.5 min, 80 calls). No E4B LB score exists yet; small-model
  ties go to the earlier submission. b28 is mostly a 5.5-min time-cap test (calls rarely bind:
  median 15.5-21, 1-6/24 runs over 28) with a ~10.9 h worst case: later, if at all.

**2026-10-30 ~20:15 UTC - LB anchor submitted (user ran it)**
- **57816215**: public notebook `honghanhhh/gemma-4-baseline-lb-0-24`, unchanged (31B; 8 min cap,
  **28 tool calls**, 240 s command timeout, keeps edit_file/write_file). Same configs as
  `flexonafft/gemma-4-budget-aware-coding-agent-v2` (0.22) except a reworded system prompt.
  Purpose: anchor our 0.13 (57691033) against the field. ~0.2 -> our agent is the gap;
  ~0.13 -> our score was noise / scorer is harsh.
- Biggest config difference to ours: they bound the budget by tool calls (28) with a long time cap;
  we use 4.5 min / 50 calls and 46% of our panel runs hit the time cap. Test on panel24 when the
  GPU quota resets (also the queued g4-panel24-e4b-lora run).
- Kit files are in runs/anchor_lb024 and runs/anchor_budget_aware on the Mac (not committed).

**2026-10-30 evening - first full E4B LoRA run on the Mac (done)**
- 1,200 iterations (~1.2 epochs over 981 examples, max 16k), r16, all 42 layers, lr 1e-4, ~337 tok/s,
  train peaks 8-12.4 GB. Validation (50 examples): 0.678 (start) -> 0.582 (100) -> 0.546 (400) ->
  0.534 (600) -> 0.522 (900) -> **0.515 (1000, kept as best/)** -> 0.532 (1100) -> 0.531 (1200).
- After ~iter 981 (second pass over the data) train loss drops to ~0.2 and val loss rises: the
  second epoch starts to memorise. Best = end of epoch 1. Lower val loss alone does not count
  (MAC_LORA.md): the Kaggle panel24-e4b-lora run decides (base E4B: 5, 2, 3 /24).
- Next: export best/ to PEFT, refresh the kit, run g4-panel24-e4b-lora on Kaggle (~1 h GPU).
- Kaggle GPU quota for this week is used up (30 h): the panel24-e4b-lora push waits for the weekly
  reset. Meanwhile the Mac trains a fallback, `tools/mlx_lora_e4b_omlp.yaml` (o_proj + MLP only,
  1,000 steps, -> adapters/e4b_lora_omlp), in case vLLM rejects q-only LoRA on the KV-shared layers.

**2026-10-30 morning - Mac probe: E4B LoRA fits at 16k**
| max length | train peak | val peak | tok/s | examples (train/valid) |
|---|---|---|---|---|
| 8,192 | 9.2-9.6 GB | 7.1-7.5 GB | 267-314 | 604 / 108 |
| 12,288 | 10.5-10.9 GB | 7.1-7.5 GB | 322-351 | 893 / 152 |
| 16,384 | 12.0-12.3 GB | 7.1-7.5 GB | 332-349 | 981 / 172 (all) |
Was 22.7 GB at 8.2k and 42.5-44.8 GB at 16k. Faster too (180 -> ~340 tok/s at 16k). Under the 17.8 GB
limit with ~5.5 GB margin, so the config now uses `max_seq_length: 16384` (every example trains).
Next on the Mac: the smoke test, then the overnight run (MAC_LORA.md steps 4-5).

**2026-10-30 ~00:50 UTC - Mac LoRA memory: layer-by-layer backward (CPU-tested, Mac probe pending)**
- Cause of the remaining ~2.7 GB per 1k tokens: the backward pass as ONE MLX autograd graph. Even with
  every layer checkpointed, MLX kept ~16x each layer's input alive (CPU model with the real E4B widths,
  3-6 layers: 0.33 GB per layer per 2k tokens; KV sharing made it worse). On top of that, one E4B
  layer's backward at full length holds ~770 KB/token (fp32), mostly MLP temporaries.
- Fix (`tools/mlx_train_lora.py`, same math): forward stores each layer's input; backward by hand,
  one layer at a time, each layer in 1,024-token chunks (after-attention part, attention in query
  blocks, q/k/v part); KV-shared layers pass key/value gradients back to their producer. Forward and
  validation use the same chunks. Tests: loss identical, gradients 4e-6 vs mlx-lm (also 5/8-token
  chunks), 1e-5 vs fused attention at 4k; end-to-end probe/train/PEFT export OK, same losses as before.
- CPU numbers (real widths, fp32, above weights): 3 layers 2k/4k/8k = 1.72/1.84/2.41 GB (before:
  4k 3.38 with whole-layer backward; one graph 6 layers 2k 2.80). Extra layer now = its stored input
  only (11-15 KB/token vs ~163). Projected Mac: ~10 GB at 8k, ~13 GB at 16k (not yet measured).
- **Mac command** (one line after `cd ~/gemma4-dev-agent && git pull && source .venv/bin/activate`):
  `for n in 8192 12288 16384; do python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml --iters 3 --longest-first --max-seq-length $n --steps-per-eval 1000 --val-batches 2; done`
  Read the `train loss ... peak mem` lines; keep the largest length under ~16 GB as `max_seq_length`.
  Fallbacks if 16k is over: `--attn-block 512`; then 12288. The iogpu wired-limit change should not be needed.

**2026-10-29 late - Mac memory probes (real E4B, 24 GB Mac, GPU limit ~17.8 GB)**
| trainer | 16k tokens | 8k tokens |
|---|---|---|
| mlx_lm.lora | OOM | OOM |
| mlx_train_lora (vocab-chunked loss) | 138-149 GB (swap, ~100 tok/s) | - |
| + blockwise attention (1,024-query blocks) | 42.5-44.8 GB (180 tok/s) | 22.7-22.9 GB (280 tok/s) |
Still ~2.7 GB per 1k tokens: not yet trainable. Data rebuilt on the Mac to 16k: 981 train / 172 valid
examples (604 / 108 fit 8k). Validation (no grad) peaks ~8 GB. Next: find the remaining per-token
cost (CPU tests in tools/mlx_tests/), then one probe on the Mac.

**2026-10-29 - Mac LoRA training unblocked (code side)**
- The Mac session hit out-of-memory at every length (8k, 6k; a 4k probe peaked ~18 GB vs ~17.8 GiB).
  Cause: mlx_lm.lora's loss builds full-vocabulary logits (262k) for every position; layer
  checkpointing works on Gemma 4 (checked). New `tools/mlx_train_lora.py`: logits only for the
  trained last turn, eagerly in 256-token chunks, then one backward pass of sum(hidden * dL/dhidden).
  Tiny Gemma 4 on CPU (real vocab): same loss, gradients to 1e-5; 2k tokens 13.0 GB -> 1.7 GB; flat as
  the trained turn grows; end to end train/eval/best/PEFT export OK. Refuses an unpatched template.
- Mac setup: repo at ~/gemma4-dev-agent (branch main-vfhxfs), venv + Kaggle token working, model
  downloaded. Cloud session cannot attach the folder (Remote Control refuses it with no reason);
  the user drives a Mac-local Claude session instead.
- Next on the Mac: rebuild data with --max-tokens 16384, memory probe (MAC_LORA.md step 4), then the
  overnight run.

**2026-10-29 (UTC) - first LB score**
- **57691033 (31B v3, thinking 2048, 4.5 min): public 0.13** (~7.5/58). Practice panel24 gave 12/24 (50%),
  so the hidden test repos are much harder for this agent than fastapi/rich. Field (PLAN, Oct 24): top 0.24,
  public Budget-Aware notebook 0.22. The CLI shows no scorer runtime, so the 5.0 min cap stays unproven.
- Mac LoRA run: waiting for the user to share the repo folder on the Mac through Remote Control.

**2026-10-28 06:15 UTC = 07:15 Rome**
- LB 57691033 still PENDING (~24 h in queue).
- Milestone: **adapter export path, MLX -> PEFT -> submission** (CPU only).
  - Harness rules read from adk_submission 0.2.13: adapters live in `adapters/<name>/` as
    `adapter_model.safetensors` + `adapter_config.json`, chosen by a top-level `adapter: <name>` in
    agent.yaml; rank is read from the config and rounded up to vLLM buckets (1, 8, 16, 32, ...).
  - `tools/mlx_to_peft.py`: key names from the public kit adapter that passed a served-output check,
    A = lora_a.T, B = lora_b.T, alpha = scale x r. Synthetic adapter: max diff 3e-5 vs the mlx formula.
    Caught a real bug on the way (numpy transpose views were saved untransposed: diff 145 before the fix).
  - `make_variant.py --adapter`, `build_submission.py --adapter`, `refresh_kit.sh` adds `agent_e4b_lora`
    when a PEFT dir exists, notebook `kaggle/panel24-e4b-lora`. A zip with a synthetic adapter compiles
    and the official `discover_adapters` finds it (rank 16).
  - Open risk: E4B's KV-shared layers have no k/v projections; whether vLLM accepts a q-only LoRA there
    is only testable on Kaggle (fallback: train o_proj + mlp only).
- **Overall progress: ~58%** (E4B 44 -> 48%: train -> export -> eval path complete, waiting on the Mac
  training run and GPU quota).

**2026-10-27 21:55 UTC = 22:55 Rome**
- Milestone: **E4B LoRA data pipeline + Mac recipe** (no GPU used). Guide: `docs/MAC_LORA.md`.
  - `tools/convert_kit.py`: public kit native runs -> our format. 80 of 103 kept on 50 tasks (15 loops,
    8 failed edits/writes dropped); 101/101 scratch-path rewrites checked.
  - `tools/extract_sft.py` fixed: it wrote `thinking` (the Gemma 4 template ignores it; it renders
    `reasoning`/`reasoning_content`) and JSON-string arguments (the template raises on them). Our 3
    31B panel runs give 14 tasks.
  - `tools/sft_to_mlx.py`: one example per assistant step (mlx-lm trains only the last message), held-out
    tasks for validation, length filter, optional template patch (thinking on, as vLLM serves).
    Tested here with the real E4B tokenizer: 710 of 1,197 steps fit 8k tokens (602 train / 108 valid,
    5 prefix mismatches dropped); rendering checked by eye (think line, thought channel, tool calls).
  - `tools/mlx_lora_e4b.yaml`: r 16, scale 1.0 (mlx default is 20), all layers, q/k/v/o/gate/up/down,
    lr 1e-4, 1,200 iters, 8k context, grad checkpointing. Base: mlx-community/gemma-4-E4B-it-qat-4bit
    (the QAT weights the scorer serves). Not run: there is no Mac in this container.
- Not done: MLX -> PEFT adapter export and the harness adapter rules; Kaggle eval of the adapter.
- **Overall progress: ~57%** (E4B 36 -> 44%: data + training recipe ready).

**2026-10-27 21:10 UTC = 22:10 Rome**
- LB 57691033 still PENDING (~15 h).
- Milestone: **public LoRA data assessed** (`dmitriigluzdov/gemma-4-serving-and-lora-verification-kit`).
  - License OK: measurements/native trajectories CC BY 4.0, utilities Apache-2.0 (credit Dmitrii Gluzdov;
    native runs use the Budget-Fit config by Wilmer E. Henao, Apache-2.0). The rules page text could not be
    pulled with this CLI version; the kit is a free public Kaggle dataset, which the standard Kaggle external
    data clause allows. Worth a look at the Rules page on the site before training.
  - Native tier: 103 resolved Gemma 4 31B runs on 55 SWE-rebench tasks (52 repos, none from the competition),
    1,766 steps with reasoning, OpenAI-style messages + served token ids. External tiers: 1,553 Qwen3-Coder
    runs (~4 GB) adapted to the tools, unverified.
  - **Mismatch with our agent**: they use the 9-tool harness format; 343 of 1,618 calls are `edit_file` /
    `write_file`, which we removed (parser corruption). The system prompt is Budget-Fit's, not ours.
    Usable only after conversion: our system prompt + toolkit install step, `edit_file` -> `run_command`
    `edit.py` heredoc, `write_file` -> `cat > path <<'EOF'`, with re-synthesised edit.py observations.
  - Caveats: the kit's own short adaptation test lowered held-out loss but solved *fewer* tasks; nobody has
    shown a public LoRA gain over a base model.
- Small-model context (PLAN): E4B slot targets the $10k small-model bonus; best public small-model LB was
  0.06 (Oct 20). Our E4B prompt-only panel24 runs: 5, 2, 3 /24 (~14%). An E4B LB submission would tell us
  where we stand before any LoRA work (needs the user's yes; one pending at a time).
- **Overall progress: ~55%** (E4B 33 -> 36%: training data found and its conversion path is clear).
- Next: converter `tools/convert_kit.py` (native tier -> our tool format, SFT jsonl) + an MLX LoRA recipe for
  the Mac (M5 Pro, 24 GB); or first an E4B LB submission.

**2026-10-27 20:10 UTC = 21:10 Rome**
- LB 57691033 still PENDING (~14 h in queue).
- Milestone: **loc.py v3 for terse issues** (CPU only). Local bench on the 46 terse sound tasks (snapshots
  fetched to scratch, .py only): Hit@1/3/5 46/67/76% -> 48/72/78%. Changes: fastapi docs tasks ("📝 ...") now
  search `docs_src/` (their gold patches edit tutorials the tests import: 2 of 3 found); plain query words
  equal to a function name get +4 on terse (<300 chars) queries. A first version applied both to every query
  and cost 2 tasks at Hit@1 on the full set, so both are now gated. Full 129-task bench (Kaggle CPU):
  56.6/76.0/82.9/88.4 vs v2 55.8/74.4/82.2/86.8. Shipped in agent/ (both variants via the kit); the
  candidate zip is rebuilt.
- Remaining terse misses are not localisation: e.g. "preserve newlines", "fix fonts", "empty with end" name
  no symbol. The 31b-terse prompt (edit early) is the lever there; it waits for GPU.
- **Overall progress: ~54%**.

**2026-10-27 13:21 UTC = 14:21 Rome**
- Tried to launch `kaggle/terse10` (31b-terse on the 10 terse panel24 tasks; baseline 10/30 over 3 runs):
  **refused, "Maximum weekly GPU quota of 30.00 hours reached"**. Kaggle counts our 4xL4 runs at more than
  our wall-clock estimate (we had ~13 h): quota is fully spent. Notebook is committed, ready for the reset.
- Plan without GPU (user: "one by one"): (1) LB submissions as the eval (scorer compute is not our quota;
  1/day, one pending), (2) terse10 at the reset, (3) loc.py tuned for terse issues on a Kaggle CPU notebook,
  (4) E4B LoRA data from the public kit (license check) + MLX on the Mac, (5) paper track (decide by Nov 5).

**2026-10-27 13:10 UTC = 14:10 Rome**
- LB 57691033 still PENDING (~7 h in queue).
- Milestone: **why 10 panel24 tasks are never solved** (31B v3, t1024, cap5):
  - 3 never get any patch: rich_3521 "Segment.split_cells fix", rich_3935 "fix for padding width",
    rich_4076 "preserve newlines": each issue is ~75 chars + a link the agent cannot open.
  - 2 edit the wrong file every time: fastapi_13920 (_compat/shared.py vs dependencies/utils.py),
    rich_3944 ("fix fonts").
  - 2 hit the gold file every time but fail: fastapi_14258 (FastAPIError vs assert), fastapi_14479
    (message text the tests do not use: unwinnable).
  - **Terse issues are common**: <300 chars in 46/103 sound tasks (<150: 30). Solve rate on panel24 over 3
    runs: terse 33% (10 tasks) vs detailed 64% (14 tasks). Biggest gap found so far.
- Built (not run): variant `31b-terse` adds one paragraph to workflow step 2: no more detail exists, read the
  named function and its tests, pick the most likely edge-case defect, edit by call 10. Kit dir
  `agent_terse` on the next refresh. Test plan for the GPU reset: data79 baseline first (includes ~36 terse
  tasks), then `31b-terse` on all 46 terse sound tasks (~3 h) and compare on the same tasks.
- **Overall progress: ~53%** (31B 50 -> 53%: largest remaining failure class identified, fix ready).

**2026-10-27 12:45 UTC = 13:45 Rome**
- LB 57691033 still PENDING (6.5 h in queue).
- Milestone: **31B data run ready to launch** (not launched: GPU ~13.2/15 h this week). Notebook
  `kaggle/data79` = current agent (thinking 1024, 4.5 min) on the 79 sound tasks not in panel24 (fastapi 48,
  rich 31), concurrency 1, mounts `g4-test-deps` (the 31 newly sound fastapi tasks need it to be graded).
  Estimate ~5.3 h GPU (79 x ~225 s + model load). Uses: (1) with panel24-t1024 it gives a 103-task local
  score for the shipped config (noise ~+-2 instead of +-2 on 24); (2) resolved traces for the E4B LoRA via
  `tools/extract_sft.py` (expect ~40-50 tasks). Launch at the weekly GPU reset:
  `kaggle kernels push -p kaggle/data79`.
- **Overall progress: ~52%** (E4B 30 -> 33%: LoRA data run prepared).
- Next: LB score when it lands; then the data run after the reset.

**2026-10-27 12:40 UTC = 13:40 Rome** (milestone mode, one per "continue")
- LB 57691033 still PENDING (submitted 05:57 UTC). Only one scoring run can be pending, so the next
  submission waits for it anyway; 0/1 left today.
- Milestone: **next submission ready** (not submitted). `dist/submission.zip` = thinking-1024 agent, sha256
  0e0e0900c8ec..., commit 7aa4632, compiles. vs the pending one (1792cf4): thinking 2048 -> 1024 and the
  tests.py fix only (panel24: 12/24 both, 223 vs 243 s/task). `build_submission.py` now also runs the phase-4
  zip checks (no ../ or absolute paths, no symlinks, <= 3 GB) and writes `dist/<zip>.manifest.txt` (zip
  sha256, commit, dirty flag, per-file hashes) so each LB entry maps to code.
- Reminder from PLAN: paper track (due Nov 12, separate signup) needs a decision by Nov 5.
- **Overall progress: ~51%** (selection phase 0 -> 5%: pre-submit checks automated).
- Next: when 57691033 scores, record score + runtime, then ask the user about submitting this zip.

**Batch of 10 milestones (user: "continue with the next 10"), 2026-10-27 06:10-09:52 UTC = 07:10-10:52 Rome**
1. Done: E4B prompt overlay in `tools/make_variant.py` (`"prompt"`: exact-once text swaps in system.md):
   state the cause before editing; after the edit a mandatory `/tmp/check.py` running the issue's example;
   no submit while check/tests fail (unless <25% budget left). 31B output unchanged. Kit refreshed.
2. Done: launched `g4-panel24-e4b` v3 (overlay + tests.py fix) at 06:12 UTC, ~1 h. 31B not re-run
   (tests.py change barely touches it: 3/24 runs used tests.py) to save GPU (~6 h left this week).
3. Done: both variants compile with adk-submission 0.2.13 (scratch zips, `dist/` untouched). `compare_runs.py`
   gains `check_after_edit` (runs with a /tmp check after the first edit) and `submit_tests_red` (submitted
   while the last tests.py run failed). Baseline: 31B v3 15 / 2, E4B v2 0 / 13.
4. Done: why 31B v3 has 7/24 no-patch runs. All 7 hit the cap with **no edit at all**, though loc.py
   pointed at the right file at ~10 s. Time goes to a few **long thinking steps** (>25 s, ~50 s each, ~6-7k
   chars of thought = ~2k tokens, i.e. at the 2048 thinking cap): 64% of the time in no-patch runs (45% in
   patched runs), 3-4 such steps per run. Also: 0 `get_status` calls in 24 runs, and rich_3935 still ran 5
   probe scripts before any edit. Next lever: thinking_budget 2048 -> 1024 halves those steps (~25 s).
   The 12-task test in Oct (v2, 4/12 vs 4/12) was too small to tell.
5. Done: variant `31b-t1024` (make_variant `thinking_budget`), kit dir `agent_t1024`, notebook
   `kaggle/panel24-t1024`, launched 06:18 UTC (~1.7 h). Token math from v3 traces: 30/452 steps exceed
   ~1.1k tokens; capping saves ~15% of output tokens (~26 s/task), so expect a modest speed-up.
6. Done: practice notebooks can install the missing test-only packages: private dataset
   `omidhaghverdi/g4-test-deps` (inline_snapshot 0.36.1, dirty_equals 0.11, asttokens, executing; --no-deps so
   pytest/rich stay as they are), optional install in `kaggle/runner.py`. **Gold check v3: 103/129 sound**
   (was 72): fastapi 29 -> 60, rich 43, requests 0/13 (httpbin fixture), httpx 0/1. No task lost.
   `kaggle/sound_tasks.json` now lists the 103. Panel notebooks do not mount g4-test-deps yet (keeps runs
   comparable; panel24 tasks were all sound without it).
7. Done: **E4B panel24 v3 (prompt overlay + tests.py fix): 3/24** (v1 5, v2 2). Behaviour changed as asked
   (check after edit 0 -> 10 runs, submit with red tests 13 -> 2, probe time 0 -> 9%) but the score did not,
   and mean time stayed ~117 s of 270. In 4 of 8 runs with a check, E4B submitted with the check failing,
   against the prompt. Verdict: prompt-only E4B tops out far below 31B (3-5 vs 12/24); E4B work pauses until
   a LoRA (needs a 31B data run over the 103 sound tasks for traces). The overlay stays in the e4b variant.
8. Done: **31B thinking_budget 1024: 12/24** (= v3 at 2048; 11 tasks in common), mean 223 vs 243 s/task,
   no-patch 4 vs 7, cap timeouts 9 vs 10, median first edit 102 vs 115 s, submits with red tests 0 vs 2.
   Same score, 8% faster: **adopted as the default** in `agent/configs/sampling.yaml` (the e4b variant inherits
   it). Projection at 4.5 min: 120 x (223 + 57 s scorer overhead) = 9.3 h. The `31b-t1024` variant is
   replaced by `31b-cap5` (time cap 5.0 min) to test what the saved time buys.
9. Done: launched `g4-panel24-cap5` (thinking 1024 + 5.0 min cap) at 08:00 UTC, ~1.7 h. GPU this week
   incl. it (it queued until ~08:10, ran 99 min): **~13.2 h of ~15 used**, so no more GPU runs this week.
10. Done: **cap 5.0 min (thinking 1024): 13/24** (+rich_3480; within the ~+-2 noise), mean 247 s/task
   (4.5 min: 223), no-patch 6, cap timeouts 8. Projection: 120 x (247 + 57 s overhead) = 10.1 h, just under
   the 10.5 h rule and with no margin for slower private tasks. Decision: **keep 4.5 min** until the LB run
   gives the real scorer time; then 5.0 is a cheap +0-1 task option. `31b-cap5` variant stays for that.
- **Batch 10/10 complete. Overall progress: ~50%** (setup 95 -> 97%: 103/129 sound; 31B 45 -> 50%: faster
   default with the same score, cap tested; E4B 25 -> 30%: prompt-only track concluded; selection 0%).
- LB submission 57691033 still PENDING at 09:52 UTC.
- Next candidates: (1) record LB score + scorer runtime when it lands; (2) a submission of the thinking-1024
   agent (needs the user's yes; `python tools/build_submission.py` rebuilds dist/submission.zip);
   (3) next week's GPU: 31B data run over the 103 sound tasks (traces for an E4B LoRA and a bigger, less noisy
   panel); (4) phase 4 selection plan.

**2026-10-27 06:05 UTC = 07:05 Rome** (new session took over; milestone mode: one per "continue")
- LB submission 57691033 still PENDING.
- Milestone: **why E4B's fixes are wrong** (panel24-e4b-v2 vs 31B v3 traces, CPU only):
  - Localisation is fine: 21 patches, 14 in the gold file, only 2 resolved, so 12 same-file wrong fixes.
  - **E4B never checks the behaviour**: 0 repro/check scripts in 24 tasks (31B: median 3 per task, after its
    first edit). It only runs `tests.py`, whose existing tests do not cover the new behaviour, then submits.
    It uses ~114 s of the 270 s cap (median first edit 49 s): over half the budget is left unused.
  - Its fixes are guesses: e.g. rich_3471 swaps `append_text(content)` for `self._text.append(content)`,
    rich_3278 adds a skip in the tokenizer loop instead of changing the regex; tests pass, hidden tests fail.
  - It submits with failing tests (rich_3894: test_render failed -> submit_patch).
  - **`tests.py` was broken on fastapi** (both models): one picked test file imports `inline_snapshot`
    (not installed offline), so the -x run stopped with a collection ImportError: 10/12 fastapi E4B
    runs got only that error and treated tests as "environment, ignore". Also E4B called `tests.py`
    with no path in 13/24 tasks (usage error, wasted call).
- Fix shipped (both variants, kit refreshed): `tests.py` now collect-checks the candidate files, skips the
  unimportable ones with a one-line note, and defaults to the `git diff` source file when no path is given.
  Tested on a toy repo (missing-module file skipped, rest run, `-k` passes through).
- **Overall progress: ~47%** (E4B phase 25% -> 30%: failure cause found, tool fix in).
- Next: E4B-only prompt overlay in `make_variant.py` (after the edit, write one /tmp check that runs the
  issue's example and asserts the expected result; do not submit while it or tests.py fails; use the spare
  time), then one E4B panel24 run (~1.5 GPU h) to measure it together with the tests.py fix.

### Earlier (2026-10-27 05:58 UTC = 06:58 Rome)
- **First LB submission made** with the user's explicit approval: ref 57691033, `dist/submission.zip`
  (sha256 d5374c94bd4b..., agent at commit 1792cf4 = 31B v3: edit-first prompt, loc.py v2, 4096 output cap;
  panel24 12/24). Re-checked before submitting: same hash as validated, compiles, 0/1 used today.
  Expect the score in ~14-33 h (queue). Note the scorer's total runtime when it lands (time-cap calibration).
- Batch milestone 10 done: E4B panel24 v2 (loc.py args fix): **2/24** (v1: 5/24). loc.py calls 24 ok / 0 failed
  (v1: 16/28 failed). Union v1+v2 = 6, solved in both = 1: E4B is very noisy here and localisation is not
  its limit. Batch 10/10 complete.
- **Overall progress: ~46%** (setup phase 80% -> 95% with the first LB submission).
- Next: wait for the LB score; meanwhile look at why E4B's fixes are wrong (it reaches the gold file now).

### Earlier (2026-10-26)
**2026-10-26 21:43 UTC = 22:43 Rome** (branch `main-vfhxfs`). Times here are UTC; the user is in Rome (UTC+1).
- Working mode: the user asked for the next 10 milestones in a row (no submission without their yes), and
  wants the **overall** progress % reported with each finished milestone. Batch: 9/10 (milestone 9 = E4B v2 launched; 10 = collect it).
- **Overall progress: ~45%** (31B phase 40% -> 45%: v3 is the best config so far) (E4B phase 15% -> 25% after its first measured run). Previous: ~40% (PLAN phases, weighted): 0 setup 10% x 80% (no LB anchor yet; 72/129 sound
  vs >=120 target) + 1 tools 15% x 100% + 2 31B harness 35% x 40% (fixes in, score flat at 11/24, no LB, grid
  partly done) + 3 E4B 25% x 15% (variant + first run, no LoRA) + 4 selection 15% x 0%. 37 days to Dec 2.
  Plan: (1) compare_runs tool, (2) collect panel24 v3, (3) E4B agent variant, (4) E4B panel run, (5) collect E4B,
  (6) distillation-data extractor, (7) time-cap projection, (8-10) from results.
- Done: (1) `tools/compare_runs.py`; (3) E4B variant: `tools/make_variant.py` (model swap +
  max_tool_calls 80), kit now holds `agent/` and `agent_e4b/` (`sh tools/refresh_kit.sh`), runner picks one via
  `AGENT_NAME`, `build_submission.py --variant e4b` -> `dist/submission_e4b.zip` validates;
  (4) launched `g4-panel24-e4b` (same 24 tasks, E4B), 21:42 UTC; (6) `tools/extract_sft.py`: resolved traces ->
  chat SFT jsonl (thought summaries + tool calls + observations; drops raw tool-call text and 3x loops; shortest
  run per task). From the 4 panel runs: 30 resolved -> 11 tasks kept (fastapi 6, rich 5) in data/sft/ (gitignored).
  Far too few for a LoRA; needs a 31B data run over all 72 sound tasks and the public kit (license unchecked).
  (7) time-cap projection (Results): 5.0 min is the most the 10.5 h rule allows; config stays at 4.5 (user decision).
  (5) **E4B panel24: 5/24 (21%)**, 118 s/task (projected 3.9 h/120), 0 timeouts, 0 raw tool-call text. It always
  submits, after ~13 calls (median first edit 52 s), and ran tests in 24/24 runs (43 calls; 31B v2: 10/24). It
  leaves ~150 s unused; it edits the wrong file in 5 of the 7 tasks 31B solved and E4B did not.
  (8) Cause found and fixed: E4B calls `loc.py "words"` (arguments); the sandbox stdin is an empty pipe, so
  loc.py printed its usage. 28/44 E4B loc calls failed (19/24 runs); 31B: 0. loc.py now accepts arguments.
- Running on Kaggle (both at once): `g4-panel24-31b` v3 (edit-first, since 21:38 UTC, ~1.7 h) and
  `g4-panel24-e4b` v1 (since 21:42 UTC, est. ~1 h). GPU this week incl. both: ~8.4 h of ~15.
- (2) **31B panel24 v3 (edit-first + 4096 cap): 12/24**, best so far (v1 11, v2 11). Health improved again:
  no-patch 10/8/7, probe-script time 42/35/28%, raw tool-call msgs 16/2/0, median first edit 130/122/115 s.
  `dist/submission.zip` rebuilt from this agent (+ loc.py args fix, unused by 31B) and validated.
  **Waiting for the user's yes to submit it** (1/day; submitted with `kaggle competitions submit -f`).
- Rules read (`kaggle competitions pages list --content`): submission = `submission.zip` upload (Evaluation);
  max 1/day, 2 finals; one account per person; AutoML tools allowed with a licence; no private sharing of
  Competition Code outside the team. Nothing on API/CLI submission or AI assistants.
- Running: `g4-panel24-e4b` v2 (loc.py args fix), launched 22:44 UTC, ~50 min.
- Next step, exactly: collect both runs when done with
  `kaggle kernels output omidhaghverdi/<name> -p runs/<name>[-vN]` and `python3 tools/compare_runs.py ...`.

## Results

### loc.py Hit@k (g4-bench-loc, 129 public tasks, query = problem + hints)
| version | Hit@1 | Hit@3 | Hit@5 | Hit@10 | rich Hit@5 | fastapi Hit@5 |
|---|---|---|---|---|---|---|
| v1 | 48.8 | 62.0 | 70.5 | 79.8 | 62.5 | 70.1 |
| v2 (URL strip, stemming, path words, split fix) | 55.8 | 74.4 | **82.2** | 86.8 | 81.2 | 79.1 |
| v3 (docs_src on docs titles, word = symbol boost on terse queries) | **56.6** | **76.0** | **82.9** | **88.4** | 79.2 | 82.1 |

In-sample repos, so expect less on the private test repos. Bar was 61%, so loc.py ships.

### E4B panel24 v1 (same prompt as 31B v3, max_tool_calls 80): 5/24
Solved: fastapi 9425 14301 14458, rich 3894 3905 (fastapi_14458 was not solved by 31B v2). Union with 31B v2: 12/24.
Mean 118 s/task, no cap timeouts, every run called submit_patch.

### Time-cap projection (panel24 v1+v2, 48 task runs)
46% of runs hit the 4.5 min cap; non-capped runs average 216 s; capped runs take cap + 5 s.
Ours: 243 s/task = 8.1 h per 120 tasks. The scorer reportedly took ~10 h at 4.5 min (discussion 746250),
i.e. ~57 s/task of extra overhead (container setup). Worst case (every capped task uses the whole new cap):
| cap | s/task (ours) | 120 tasks, ours | scorer-calibrated |
|---|---|---|---|
| 4.5 min | 243 | 8.1 h | 10.0 h |
| 5.0 min | 257 | 8.6 h | 10.5 h |
| 5.5 min | 271 | 9.0 h | 10.9 h |
| 6.0 min | 284 | 9.5 h | 11.4 h |
The plan's rule is <= 10.5 h (1.5 h under the 12 h hard fail), so 5.0 min is the ceiling, with no margin left
for a slower private test set. Recommendation: stay at 4.5 until a first LB run measures the real scorer time.

### Why tasks fail (all 4 panel runs, 72 task runs)
- **No patch at all: 31/72 runs.** In 26 of them the agent had the gold file open within ~15 s (call 2-3).
  Localisation is solved; the agent does not commit. Probe/repro scripts (`python3 -c`, `python3 <<EOF`,
  `cat > /tmp/x.py`) are 5.0 calls/run and **45% of the time** (~102 s/run), despite "max 2 repro attempts".
- Never solved in any run (10 tasks):
  - no patch every time: rich_3521, 3471, 4076, 3935, 3480 (the time problem above);
  - wrong patch: fastapi_14479 (agent copied the issue's message "Query param 'data' must be of one of the
    supported types" exactly; the gold and tests use "Query parameter ... must be one of": unwinnable),
    fastapi_14258 (raised FastAPIError; tests expect AssertionError, as the neighbouring `assert` checks use),
    rich_3944 (issue is just "fix fonts"), fastapi_13920 (PEP 695 support implemented in the wrong place),
    fastapi_14616.

### Panel24 v2 (run_command call wording): 11/24
Flipped vs v1: gained rich_3894, fastapi_9555, fastapi_11194; lost rich_3278, fastapi_14458, fastapi_14873.
Union v1+v2 = 14/24; both = 8/24. Per-task flip rate ~25%, so +-2 tasks on 24 is noise.

### Panel24 v1 = baseline (thinking 2048, edit.py fallback, imagined-edit guard): 11/24
| | rich | fastapi |
|---|---|---|
| resolved | 2943 3067 3278 3905 4077 | 9425 14301 14458 14492 14794 14873 |
| not resolved | 3471 3480 3521 3894* 3935 3944 4076 | 9555 11194* 13920 14258 14479 14616 |

\* ended early by a malformed tool call. 10/24 hit the 4.5 min cap; 10/24 ended with an empty patch;
6/24 called submit_patch.

### Panel run v2 (thinking_budget 1024 + edit.py backslash fallback): 4/12
| task | v1 | v2 | v2 note |
|---|---|---|---|
| rich_4077 | no | **yes** | |
| rich_3894 | no | **yes** | submitted at 174 s |
| fastapi_14492 | no | **yes** | submitted at 51 s |
| fastapi_14301 | yes | yes | same patch, but 277 s instead of 135 s |
| fastapi_14873 | yes | no | no edit |
| fastapi_9425 | yes | no | no edit, 14 duplicate calls |
| fastapi_11194 | yes | no | no edit |
| others (13920, 3944, 3521, 3471, 3278) | no | no | |

Step latency fit (both runs, ~265 steps each): **~3 s + 28 ms per output token** (~36 tok/s decode); output
tokens are ~80% of the time. Mean output per step is ~300 tokens in both runs, so the thinking cap rarely binds.
Lessons: (1) a 12-task panel has large run-to-run variance (each task flips with p~0.3), so it can only detect big
effects; (2) speed must come from fewer steps, not shorter ones; (3) ~25 steps fit in 4.5 min.

### Panel run v1 (g4-panel-31b, fixed toolkit + prompt, 4.5 min cap, 12 sound tasks): 4/12
Mean 246 s/task, projected 8.2 h for 120 tasks. Toolkit: 21 calls, 1 failure (was 16/16 failing).
| task | resolved | calls | first edit | submitted | note |
|---|---|---|---|---|---|
| fastapi_14301 | yes | 19 | 60 s | yes | |
| fastapi_14873 | yes | 33 | 112 s | no (timeout diff graded) | |
| fastapi_11194 | yes | 30 | 222 s | no | |
| fastapi_9425 | yes | 36 | 223 s | no | |
| fastapi_14492 | no | 16 | none | yes (empty) | gold edits docs_src only; agent found nothing to change |
| fastapi_13920 | no | 17 | none | no | never ran loc.py |
| rich_3471 | no | 17 | 264 s | no | right file, edit at the last second, tests fail |
| rich_4077 | no | 26 | none | no | file_proxy.py open at 18 s, then 15 repro/probe calls |
| rich_3521 | no | 9 | none | no | 3 repros of 40-66 s each (2000 thinking tokens) |
| rich_3278 | no | 15 | 122 s (failed) | no | 6x edit.py "SEARCH not found" on a regex with backslashes |
| rich_3944 | no | 18 | 181 s | no | "fix fonts": issue has no detail |
| rich_3894 | no | 34 | none | no | never installed toolkit; 5 duplicate calls |

Takeaways: localisation is no longer the bottleneck (loc.py top-1 on most rich tasks). Time is: the model
over-verifies before editing, and thinking-heavy steps take up to a minute. The "edit by call 12" and
"max 2 repros" rules are only partly followed.

### Smoke run (g4-smoke-31b, 31B, old toolkit, 4.5 min cap, 8 tasks): 0/8 resolved
Mean 271 s/task, 15-32 tool calls/task, ~10 s per call (thinking dominates). Projected 9.0 h for 120 tasks.
| task | calls | toolkit fails | first edit | submitted | what went wrong |
|---|---|---|---|---|---|
| requests_6589 | 30 | 0 (never installed) | none | no | 17 read_file of the same region, re-ran same repro 3x |
| requests_7205 | 26 | 4/4 | 85 s (sed) | yes | edit.py missing, fell back to sed; task unsound anyway |
| requests_7315 | 21 | 4/4 | 216 s | no | `pip install .` cost 120 s; toolkit missing |
| requests_7328 | 23 | 2/2 | none | no | toolkit missing, ran out of time |
| rich_3278 | 15 | 1/1 | none | no | called `run_skill_script(...)` inside run_command; regex repro loop |
| rich_3471 | 21 | 0 (never installed) | none | no | read the right code (text.py append) but kept re-reading, no edit |
| rich_3944 | 32 | 2/2 | none | no | issue is "fix fonts" (no detail); 7 duplicate greps |
| rich_4077 | 26 | 3/3 | none | no | `run_skill_script` inside run_command; toolkit missing |

Failure modes, by impact:
1. **No edit before the cap** (7/8). The model explores for the full 4.5 min.
2. **Toolkit missing** (6/8 used it, all calls failed): the subprocess path bug, already fixed in e34b68f.
3. **Skill called wrongly**: 2/8 put `run_skill_script(...)` inside `run_command`; 2/8 skipped the install.
4. **Repeated calls**: up to 7 identical calls per task.
5. `pip install` despite the rule (1/8, cost 120 s).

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

### Why 57 tasks are unsound (g4-gold-check v2, test outputs in runs/, not committed)
- Gold re-run: 0 rich, 2 fastapi, 1 requests pass, and empty patches pass the same 3, so still 0 sound.
- Missing test-only packages in the Kaggle sandbox: `inline_snapshot` (61 test files), `dirty_equals` (33).
  Covers most fastapi failures. The scorer's Docker image may have them, so these tasks are not "bad",
  just unmeasurable here.
- requests: `httpbin` fixture missing ("recursive dependency involving fixture 'httpbin'").
- Real assertion failures: about 12 tasks (rich 3064 3130 3296 3469 3486, fastapi 14077 14851 15763 15785,
  httpx 3672, requests 6644 7315).
- Practice runs therefore use only `kaggle/sound_tasks.json` (72).

## Changes and why
1. **Toolkit paths in the subprocess sandbox** (`agent/skills/toolkit/scripts/*`).
   - The subprocess sandbox rewrites `/tmp` and `/workspace` only inside shell command strings.
   - `install.py` ran Python that wrote to the host's `/tmp/t`, while `run_command "python3 /tmp/t/edit.py"` looked in the sandbox's tmp.
   - The helpers also read the host's `/workspace`.
   - Now `install.py` uses `TEST_TMPDIR` (set to `/tmp` by Docker and to the sandbox tmp by subprocess), and the helpers walk up from the cwd to the repo's `.git`.
   - Docker behaviour is unchanged. We don't know which sandbox the scorer uses, so the fix matters there too.
2. `kaggle/runner.py` now calls `append_task_result`, so `results/<label>/{patches,test_outputs,task_results.jsonl}` exist.
3. `tools/render.py` renders the notebook scripts; `kaggle/bench/` is the loc benchmark notebook.
