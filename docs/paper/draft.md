# Draft (sections in progress; target 3,000 words total)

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
