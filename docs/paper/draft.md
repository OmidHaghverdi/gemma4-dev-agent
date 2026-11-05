# Draft (sections in progress; target 3,000 words total)

## Abstract

We build a coding agent on 4-bit Gemma 4 for the Gemma 4 Developer Agent competition, where every
issue gets eight minutes and a few dozen tool calls on modest hardware. Four measurements shaped it.
Gemma's structured tool arguments break on source code (26% of `edit_file` calls in public traces), so
we route every edit through one quoted shell heredoc. A deterministic BM25 localiser finds a reference
file in its top five for 83% of public tasks, yet for 31B the main loss is not editing before the cap.
Budgets matter more than prompts: an 8-minute, 28-call configuration with Gemma's recommended sampling
turned 7 time-outs into 1 on our practice panel. Finally, we train a Gemma 4 E4B LoRA on 16k-token agent
trajectories on a 24 GB laptop by removing three memory costs in MLX (44.8 to 12.3 GB, same gradients),
and report that the adapter, healthy under MLX, hurts the agent when served by vLLM. The trainer and
its tests are released.

## 1. Introduction

The Gemma 4 Developer Agent competition asks whether an autonomous coding agent can run offline, on
the kind of hardware a developer owns. Agents built on 4-bit Gemma 4 models (31B, or E4B/E2B for the
small-model prize) fix real Python issues from private repositories under a fixed harness: about
eight minutes and a few dozen tool calls per issue, one model call at a time, twelve hours for the
whole test set. The public leaderboard tops out near 0.29, and hundreds of teams sit within a few
tasks of each other.

Under these limits, what holds a small agent back is mostly not what one would guess from frontier
agents. We report four measurements and what we changed in response:

1. **Tool-call corruption.** Gemma's structured tool arguments break when they carry source code
   (26% of `edit_file` calls in public traces). Routing every edit through a single-argument shell
   command with a quoted heredoc removes the failure by construction (section 3).
2. **Localisation.** A deterministic BM25 localiser finds a reference file in its top five for 83% of
   the public tasks, yet for 31B the main loss after localisation is not editing at all before the time
   runs out; for E4B it is editing the wrong one of several candidates (section 4).
3. **Budgets.** Time caps, call caps and sampling settings move scores by more than most prompt
   changes; a public configuration attributes a jump from 0.18 to 0.24 to sampling alone (section 5).
4. **Training on a laptop.** We fine-tune E4B with LoRA on a 24 GB laptop at 16k-token trajectories by
   removing three distinct memory costs in MLX (44.8 GB to 12.3 GB, same gradients), and report that
   an adapter that is healthy under MLX degrades the agent when served by vLLM, a result other teams
   reproduced independently (section 6).

Finally, we quantify how much evidence a claimed improvement needs: the same submission has scored
0.13 and 0.17 (section 7). All code that is not part of our submission (the trainer and its tests) is
released.

## 2. Related work

Agentless [arXiv 2407.01489] showed that a fixed localise-repair-validate pipeline is strong for its
cost, and minimal bash-only agents match tool-rich ones with strong models [mini-swe-agent]; our
single-channel design follows both. Learned localisers (LocAgent, SHERLOC) reach 78-94% file accuracy
with large models; ours is a cheap lexical member of that family. Reproduction tests help select
patches more than generate them [SWT-Bench; ReProAgent]. Within this competition, a five-seed study
found that richer scaffolding helps E4B (10.0% to 15.4%) but not larger Gemmas [Zenodo 23834104], and
another team's LoRA adapters also failed to beat their base model [Peoplerepabulic]: our section 6 adds
a memory-bounded way to train such adapters on a laptop and a second null result for serving them.

## 3. Tool-call argument corruption, and a tool design that avoids it

Gemma 4 emits tool calls in its own syntax (`<|tool_call>call:NAME{key:<|"|>value<|"|>,...}<tool_call|>`),
which the serving stack parses into JSON arguments. Public traces from the competition harness show
this step failing on exactly the tools an agent needs most: 60 of 234 `edit_file` calls (26%) and 20
of 255 `write_file` calls (8%) were rejected as missing mandatory parameters, typically when the
arguments contained backticks or triple quotes, i.e. Python source. The single-argument `run_command`
failed 0 of 1,135 times [cite the discussion threads]. A rejected edit costs a turn and often starts a
loop of near-identical retries.

**Design.** We remove `edit_file` and `write_file` and route every change through `run_command` with
a quoted heredoc, so code never sits inside a structured argument:

    python3 /tmp/t/edit.py path/to/file.py <<'EOF'
    <<<<<<< SEARCH
    exact old lines
    =======
    new lines
    >>>>>>> REPLACE
    EOF

`edit.py` applies the block, refuses ambiguous or missing matches (showing the closest lines), and
restores a Python file that no longer compiles. The helpers (`edit.py`, the localiser `loc.py`, a test
finder `tests.py`) ship as a skill whose only job is to copy them to `/tmp/t/` on the first call: a
skill script's own arguments pass through the same multi-argument parser, so the helpers are installed
once and then called through the one channel that does not fail.

**Effect.** Over three versions of our 31B agent on a fixed 24-task practice panel, assistant messages
containing raw, unparsed tool-call text fell from 16 to 2 to 0. TODO: count rejected calls in our runs
(expect 0 edit rejections by construction).

**The same failure, from training.** The adapter of section 6 reproduces this failure from the other
side: trained on correct calls and served through a different stack, it wrote calls in a malformed
syntax (`call:NAME(key=...)`) in 15 messages of one 24-task run, which the parser cannot read. Keeping
the argument surface small and string-only makes an agent more robust to both.

## 4. Deterministic localisation, and what it does not fix

A small model with 28 tool calls cannot afford to explore a repository. We give it a localiser,
`loc.py`, that ranks files and symbols for an issue in one call, with no model in the loop: BM25 over
function and class bodies (identifiers split on case and underscores, light stemming), exact matches of
identifiers quoted in the issue, and paths or traceback frames mentioned in it; tests, docs and examples
are skipped. On the 129 public tasks, the first version put a file of the reference fix first 48.8% of
the time and in the top five 70.5%; three rounds of error analysis (URL stripping, stemming, path
words, a tokenizer split bug) raised this to 56.6% / 82.9% (Hit@1 / Hit@5; Hit@10 88.4%). Public notes
report 30% for the first identifier grep and 61% top-five for grep plus BM25 [cite]. The repositories
are in-sample, so these numbers are optimistic for the hidden test repos.

**Localisation was not the bottleneck for 31B.** In 26 of the 31 runs that ended with no patch at all
(72 runs of our 31B agent), the agent had a reference file open within about 15 seconds, by its second
or third call. It found the place and then did not commit to an edit before the time cap: the failure
moves from finding to deciding (section 5). For E4B it is different: in a 24-task run, 9 of the 20
failures edited a file the reference fix does not touch, so for the small model the remaining errors are
choosing among candidates rather than finding them. Our two-attempt variant for E4B targets exactly
this (a second fix on the next candidate file, kept only if its check passes). TODO: results.

## 5. Budgets: the time cap, the call cap and sampling

The harness gives each agent four limits (minutes per task, tool calls, turns, seconds per command)
and the whole hidden set must finish in twelve hours, container setup included, or the submission
gets no score. With about 120 hidden tasks and roughly a minute of setup each (calibrated from a
scorer run reported publicly [cite]), every extra minute of cap that tasks actually use costs up to two
hours of wall clock. We first set limits defensively: 4.5 minutes, 50 calls, a 1,024-2,048-token
thinking budget, 4,096 output tokens and a low temperature. That agent solved 12 of 24 practice tasks
and 0.13 on the public leaderboard; 46% of its practice runs hit the time cap.

**Most solves need more than our cap.** The best public 31B configuration [Idris v24] spends the
budget differently: 8 minutes but only 28 calls, temperature 1.0 with top-k 64 (Gemma's recommended
sampling), a 4,096-token thinking budget and 8,192 output tokens. Its author reports going from 0.18
to 0.24 by the sampling change alone. On our panel it solved 13 of 24 (0.20 on the leaderboard for us),
and 5 of those 13 took longer than 270 s, so under our old cap they would have been cut off. Its mean
task takes 256 s (median 18.5 calls), which projects to about 10.4 hours for 120 tasks: close to the
limit, but under it.

**Calls bind before time once tools waste them.** With a 28-call cap the failures move: in the v24
run 3 tasks ran out of calls (all while editing) and only 1 ran out of time. One cause was a tool the
model kept using against the rules: `write_file` to a scratch path is always rejected by the sandbox,
and was called 15 times in that run (20 with our localiser). Giving v24 our localiser (`loc.py` in
place of its single `git grep`, section 4) cut out-of-calls failures from 3 to 0 and solved 15 of 24;
the 2-task gain is inside the noise of section 7, but the shift in failure classes is not. Thinking
budget, by contrast, mattered little for 31B: halving it from 2,048 to 1,024 tokens kept 12 of 24 and
saved 20 s per task.

**Table 5.** Failure classes on the 24-task practice panel (31B, one run each).

| configuration | solved | wrong or partial fix | wrong file | out of calls | out of time |
|---|---|---|---|---|---|
| ours v3 (4.5 min, 50 calls) | 12 | 4 | 1 | 0 | 7 |
| Idris v24 (8 min, 28 calls) | 13 | 4 | 3 | 3 | 1 |
| v24 + loc.py | 15 | 3 | 4 | 0 | 2 |

Our own agent never ran out of calls but lost 7 tasks to the clock; the 8-minute configurations
trade most of those for a few out-of-calls and wrong-file failures.
TODO: add the leaderboard column (0.13 / 0.20 / pending) and v24-loc-nw (no write_file).

The lesson for small agents is that a budget is a design choice, not a safety margin: the cap has to
leave room for the slow tasks a model can solve, and every tool that can fail eats into the call cap.

## 6. Training a Gemma 4 E4B LoRA on a 24 GB laptop

The small-model bonus asks for an agent built on Gemma 4 E2B or E4B, and LoRA adapters are allowed.
Distilling a stronger model's behaviour into E4B needs fine-tuning on agent trajectories, which are
long: in our data (981 training steps from 31B runs, each one an assistant turn with its full history)
59% of examples fit 8k tokens, 88% fit 12k and 97% fit 16k. We wanted to train on all of them on the
hardware the competition is about: a consumer laptop (Apple M5 Pro, 24 GB unified memory, of which
Metal lets a process use about 17.8 GB), with the 4-bit QAT E4B weights and MLX.

The stock trainer (`mlx_lm.lora`, LoRA rank 16 on q/k/v/o and the MLP of all 42 layers, 34.9 M
trainable parameters) ran out of memory at 4k tokens. We found three separate costs, removed each
without changing the loss or its gradients, and measured every step on the laptop (Table 6).

**1. Full-vocabulary logits.** The default loss builds logits for every position over Gemma's
262,144-token vocabulary, plus their gradient: about 4 GB per 1,000 tokens in fp32. Each of our
examples trains only its last assistant turn, so we run the backbone once, keep hidden states only
for the trained tokens, and evaluate the vocabulary head eagerly in chunks of 256 tokens, giving the
loss and dL/dh one chunk at a time. The parameter gradients then come from one backward pass of the
surrogate sum(h * dL/dh), whose gradient equals the true one by the chain rule. MLX's lazy
evaluation matters here: written as one summed graph, all chunks' logits stay alive at once; eager
chunking is what bounds the memory.

**2. The attention gradient.** MLX's fused attention is memory-efficient in the forward pass, but
its gradient materialises the full length x length score matrices; at 16k tokens a training step
peaked at 138-149 GB (swapping). We split queries into blocks of 1,024, each a checkpointed fused
attention call over only the keys it can see. Gemma 4 helps: 35 of E4B's 42 layers use a 512-token
sliding window, so those blocks see block + window keys instead of the whole prefix.

**3. One autograd graph over KV-shared layers.** Even with both fixes, and with gradient
checkpointing on every layer, memory still grew by about 2.7 GB per 1,000 tokens. Profiling a model
with E4B's real widths but 3-6 layers on CPU showed that the backward pass, built as one graph,
kept roughly 16 times each layer's checkpointed input alive; Gemma 4's KV sharing (the last 18 layers
reuse earlier layers' keys and values, which then flow between checkpointed layers) made it worse.
The same checkpointing on a plain stack of MLP layers does bound memory, so the cause is how this
graph gets scheduled. We replaced the single backward pass with a manual one: the forward pass runs
layer by layer and stores each layer's input (about 5 KB per token per layer in bf16); the backward
pass then visits the layers in reverse, recomputes each from its input, and differentiates it with
`mx.vjp` in three evaluated stages, each in chunks of 1,024 tokens: the token-wise part after
attention (output projection, norms, MLP, per-layer input), the attention core in query blocks, and
the token-wise q/k/v projections. Key and value gradients from KV-shared layers are routed back to
the layer that produced them. The forward and validation passes use the same chunks, so no
full-length MLP activation is ever built.

**Table 6.** Peak memory (GB) of a training step on the laptop, longest examples first.

| trainer | 4k | 8k | 12k | 16k |
|---|---|---|---|---|
| mlx_lm.lora | OOM | OOM | | |
| + chunked vocabulary loss | 18.3 | | | 138-149* |
| + blockwise attention | 13.8 | 22.7* | | 42.5-44.8* |
| + layer-by-layer backward | **8.4** | **9.6** | **10.9** | **12.3** |

\* above the 17.8 GB GPU limit, swapping. A forward-only validation pass peaks at about 7.1 GB, most
of it the model, so the training step itself now costs about 1.3 GB at 4k and 5.2 GB at 16k.

**Same gradients.** We check each change against mlx-lm's own loss on a small Gemma 4 with E4B's
layer pattern (sliding/full layers, KV sharing, per-layer inputs): the loss matches exactly and
the LoRA gradients agree to 4e-6, also with 5- and 8-token chunks (shorter than the sliding window);
against fused attention in one graph at 4k they agree to 1e-5. On the laptop, the first training
step at 4k gives the same loss with all three trainers (0.5420, 0.5411, 0.5410; bf16).

**It is also faster.** Throughput at 16k rose from about 100-180 to 340 tokens/s: the old graph
recomputed more and swapped. A full epoch over the 981 examples takes about six hours overnight.

**Training result.** One epoch lowers validation loss from 0.678 to 0.515 (50 held-out examples
from tasks not seen in training); a second epoch overfits (train loss about 0.2, validation back to
0.53). An adapter on only the output projection and MLP, which every layer has, reaches 0.512, a tie.
TODO: Kaggle panel24 result with the adapter vs base E4B (runs of Oct 31).

**Generality.** Nothing here is specific to our data. The chunked loss applies to any model with a
large vocabulary and a partial training target; the blockwise, window-aware attention to any model
with sliding windows; and the layer-by-layer backward to any stack of layers where one autograd graph
retains too much, including KV-shared architectures (Gemma 3n, Gemma 4). The trainer and its CPU
tests are published as a notebook (TODO link).

## 7. How much evidence a gain needs

The public leaderboard has 58 tasks, so one task is 1.7 points, and scoring is not deterministic:
the same zip has scored 0.13 and 0.17 [victorzhong0110], a public "0.24" notebook scored 0.18 on its
author's own row, and repeated runs move by about 1.5-3 tasks (standard deviation) [harshitsama]. On
our 24-task practice panel, about 15% of tasks flip between identical runs. We therefore act only on
gaps of at least 3 tasks (0.05) and repeat anything smaller; every comparison in this paper that is
below that bar (v24 vs v24 + loc.py, 13 vs 15; E4B with two attempts, 5 vs 4) is reported as a change
in failure classes, not as a gain. With hundreds of teams within 0.04 of each other, we expect the
private ranking to reshuffle much of that pack, and we chose our final submissions by repeats, not
peaks.

## 8. Conclusion

For a small, offline agent under hard limits, the cheapest gains came from removing failure modes:
a tool channel the parser cannot corrupt, a localiser that costs one call, and budgets that leave
room for slow but solvable tasks. Training is now possible on the hardware the competition is about,
but turning a lower validation loss into more solved issues needs the serving path to match the
training one exactly; we release the trainer so others can test that.
