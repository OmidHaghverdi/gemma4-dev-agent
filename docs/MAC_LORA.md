# E4B LoRA on the Mac (MLX)

Goal: distil 31B behaviour into E4B with a LoRA, for the small-model slot. Training runs on the
Mac (M5 Pro, 24 GB) with mlx-lm, so it uses no Kaggle GPU quota. Whether it helps is measured
afterwards on Kaggle (panel24-e4b with the adapter); a lower validation loss alone does not count
(the public kit's own short test lowered loss but solved fewer tasks).

## Data
| source | tool | trajectories |
|---|---|---|
| Public kit, native 31B runs (CC BY 4.0, credit Dmitrii Gluzdov; Budget-Fit config by Wilmer E. Henao) | `tools/convert_kit.py` | 80 on 50 tasks (of 103: 15 loops, 8 failed edits/writes dropped) |
| Our resolved 31B panel runs | `tools/extract_sft.py` | 14 tasks from panel24 v3/t1024/cap5 (more after the data79 run) |

`convert_kit.py` rewrites the kit runs into our agent's format: our E4B system prompt and budget,
a toolkit install call first, `edit_file` -> `edit.py` heredoc, `write_file` -> `cat > ...`
(scratch scripts moved to /tmp). `sft_to_mlx.py` turns every assistant step into one example
(mlx-lm trains only the last message of a chat example) and holds out ~10% of tasks for validation.

Step lengths (system prompt + tools + history): 59% <= 8k tokens, 88% <= 12k, 97% <= 16k. Long steps
are the late ones (edit/test/submit), so a low cap leaves mostly exploration. Data is built up to 16k;
`max_seq_length` in the config decides what trains (longer examples are skipped, never truncated).

**Train with `tools/mlx_train_lora.py`, not `mlx_lm.lora`.** mlx-lm's loss builds logits for every
position over the 262k vocabulary (plus their gradient): on a tiny Gemma 4 with the real vocabulary it
peaked at 13.0 GB for 2,048 tokens, and on the Mac it ran out of memory even at 4k (Oct 29). Our
trainer computes logits only for the trained last turn, 256 tokens at a time, eagerly: 1.7 GB
for the same 2,048-token case and flat as the trained turn grows (3.3 GB at 1k and 2k trained tokens
with 512-token chunks), same loss and gradients to 1e-5 (tested on CPU). Layer checkpointing
runs on Gemma 4, but does not bound memory there (third cost, below). The second cost was attention: mlx's fused attention keeps full
length x length scores in its gradient, so the first Mac probe peaked at 138-149 GB for 15.5-16.2k
tokens (swap; ~100 tok/s). `tools/mlx_chunked_attention.py` runs attention in checkpointed blocks of
1,024 queries, and sliding-window layers (5 of 6 in E4B) only see their 512-key window: on a tiny
Gemma 4 at 4k tokens, 4.55 GB -> 1.38 GB with the same loss and gradients (to 2e-7).

**Third cost (Oct 30): the backward pass as one MLX graph.** With both fixes the Mac still needed
~2.7 GB per 1k tokens (22.7 GB at 8.2k, 42.5-44.8 GB at 16k). A CPU model with the real E4B widths
(hidden 2560, MLP 10240, head_dim 256/512, PLE 256, window 512, real vocabulary; 3-6 layers, fp32;
`tools/mlx_tests/prof_wide.py`) showed why: one autograd pass over all layers, even with
`grad_checkpoint` on every layer, kept ~0.33 GB per layer per 2k tokens alive (~16x a layer's
checkpointed input; KV sharing made it worse: 1.37 -> 0.99 GB at 1k with it off). The same
checkpointing on a plain layer stack does bound memory, so it is MLX's scheduling of this graph.
Second, a single E4B layer's backward at full length holds ~770 KB per token in fp32 (the MLP
backward keeps ~12 tokens x 10,240 temporaries; norms/projections/residuals the rest).
Fix in `tools/mlx_train_lora.py`: the forward runs layer by layer and stores each layer's input
(~5 KB per token per layer in bf16); the backward then goes layer by layer by hand (mx.vjp, evaluated
before the next layer), and inside each layer in token chunks of 1,024 (`--attn-block`): the part
after the attention core (o_proj, norms, MLP, per-layer input), the attention core in query blocks
(sliding layers only see their window), then q/k/v. KV-shared layers send their key/value gradients
back to the producing layer. The forward and the validation pass use the same chunks, so no
full-length MLP activation is built anywhere. Same loss and gradients (test_loss2: 4e-6 vs mlx-lm,
also with 5- and 8-token chunks; test_attn: 1e-5 vs fused attention + one graph at 4k).

CPU, real widths, fp32, peak above the weights (GB):
| backward | layers | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|
| one graph, checkpointed layers (before) | 6 | 1.62 | 2.80 | | |
| layer by layer, whole layer at once | 3 | | 1.73 | 3.38 | |
| layer by layer, token chunks (now) | 3 | | 1.72 | 1.84 | 2.41 |
| same, with the forward not yet chunked | 6 | | 1.82 | 2.02 | 3.61 |
~1.65 GB of each row is the vocabulary head chunk (256 tokens x 262k, fp32), constant in length. Each
extra layer now adds only its stored input (11-15 KB per token in fp32; was ~163 KB). 8k breakdown,
3 layers: forward 1.14, head 2.06, backward 2.41. Projection for the Mac (bf16, 42 layers, weights
~6 GB): stored inputs ~0.25 GB per 1k tokens + one layer's work ~1-2 GB: ~10 GB at 8k, ~13 GB at 16k
(the CPU over-predicted the old Mac slope by ~1.3x). **Measured on the Mac (Oct 30): train peaks
9.2-9.6 GB at 8k, 10.5-10.9 GB at 12k, 12.0-12.3 GB at 16k (~340 tok/s); validation 7.1-7.5 GB.**

Ablation on the Mac (Oct 31, `tools/mlx_tests/mac_ablation.sh`):
| trainer (Mac, E4B 4-bit, LoRA r16 all 42 layers) | 4k | 8k | 12k | 16k |
|---|---|---|---|---|
| mlx_lm.lora (full-vocabulary loss) | OOM | OOM | | |
| + vocab-chunked loss (fused attention, one graph) | 18.3 | | | 138-149 (swap) |
| + blockwise attention (one graph) | 13.8 | 22.7 (swap) | | 42.5-44.8 (swap) |
| + layer-by-layer chunked backward (now) | **8.4** | **9.6** | **10.9** | **12.3** |
GB, peak over 3 training steps on the longest examples <= length (validation alone ~7.1 GB, i.e.
mostly the model). Same first-step loss at 4k (0.5420 / 0.5411 / 0.5410): same math. Oct 31 runs:
tools/mlx_tests/mac_ablation.sh -> runs/ablation (Mac). No example is <= 2k tokens, so 2k gave nothing.


All data files hold task text: keep them under `data/` (gitignored), never upload them publicly.

## Steps (on the Mac, from the repo root)
1. Environment (once):
   ```
   python3 -m venv .venv && source .venv/bin/activate
   pip install "mlx-lm==0.32.2" transformers huggingface_hub kaggle
   hf auth login            # a Hugging Face token; accept the Gemma licence on the model page first
   ```
2. Base model: the QAT weights the scorer serves (`gemma-4-e4b-it-qat-w4a16-ct`), as a 4-bit MLX build:
   ```
   hf download mlx-community/gemma-4-E4B-it-qat-4bit --local-dir models/gemma-4-E4B-it-qat-4bit
   ```
   (or convert `google/gemma-4-E4B-it-qat-q4_0-unquantized` with `mlx_lm.convert -q`).
3. Data:
   ```
   mkdir -p data/kit data/sft
   kaggle datasets download dmitriigluzdov/gemma-4-serving-and-lora-verification-kit \
       -f lora_native_resolved.jsonl -p data/kit
   python3 tools/convert_kit.py data/kit/lora_native_resolved.jsonl data/sft/kit_native.jsonl
   # our own runs (download them first: kaggle kernels output omidhaghverdi/<kernel> -p runs/<name>)
   python3 tools/extract_sft.py data/sft/own_31b.jsonl runs/panel24-31b runs/panel24-t1024 runs/panel24-cap5
   python3 tools/sft_to_mlx.py models/gemma-4-E4B-it-qat-4bit data/mlx \
       data/sft/kit_native.jsonl data/sft/own_31b.jsonl \
       --tools data/sft/kit_native.tools.json --max-tokens 16384 --patch-template
   ```
   `--patch-template` makes the local model's chat template default to thinking on, as vLLM serves it.
   Re-downloading the model undoes it; the trainer refuses to start on an unpatched template.
4. Memory probe, longest examples first (prints peak memory per iteration), at 8k, 12k and 16k:
   ```
   for n in 8192 12288 16384; do python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml \
       --iters 3 --longest-first --max-seq-length $n --steps-per-eval 1000 --val-batches 2; done
   ```
   Each line shows the peak since the previous line; the probe saves no adapter. Pick the largest
   length whose `train loss` lines stay under ~16 GB and set it as `max_seq_length` in the config
   (default now 16384, measured 12.3 GB). If 16k is just over, `--attn-block 512` lowers the per-layer part (slower); if a
   run starts swapping (tok/s collapses), stop it with Ctrl-C. Then a short smoke test:
   `... --iters 20 --steps-per-eval 10 --val-batches 5`.
5. Full run (~1,200 iterations; several hours, best overnight with the Mac plugged in):
   ```
   caffeinate -i python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml
   ```
   The adapter with the lowest validation loss is kept in `adapters/e4b_lora/best/`; checkpoints are
   `adapters/e4b_lora/<step, 7 digits>_adapters.safetensors`.
6. Quick look: generate one step with the adapter and check the tool-call format is intact:
   `mlx_lm.generate --model models/gemma-4-E4B-it-qat-4bit --adapter-path adapters/e4b_lora --prompt "..."`.

7. Export to PEFT (what the harness serves with vLLM) and check it compiles:
   ```
   python3 tools/mlx_to_peft.py adapters/e4b_lora/best adapters/e4b_lora_peft/e4b_lora
   python3 tools/build_submission.py dist/submission_e4b_lora.zip --variant e4b \
       --adapter adapters/e4b_lora_peft/e4b_lora  # needs the adk_submission venv (CLAUDE.md)
   ```
   Keys follow `base_model.model.model.language_model.layers.N.<mod>.lora_A/B.weight` (the layout
   of the public kit adapter that changed served output on the official stack); A = lora_a.T,
   B = lora_b.T, lora_alpha = scale x r. The math is checked on a synthetic adapter (max diff 3e-5).
8. Kaggle eval (when GPU quota allows): `sh tools/refresh_kit.sh "e4b lora"` uploads the kit with
   `agent_e4b_lora` (it is added whenever `adapters/e4b_lora_peft/e4b_lora` exists), then
   `kaggle kernels push -p kaggle/panel24-e4b-lora` and compare with
   `python3 tools/compare_runs.py runs/panel24-e4b-v3 runs/panel24-e4b-lora` (base E4B: 5, 2, 3 /24).

Claude Code on the Mac: its sandbox blocks Metal (and broke HTTPS for pip/hf), so GPU commands need a
sandbox exception each time unless excluded in its settings.

## Open risks
- E4B shares KV across its later layers (no k_proj/v_proj there); vLLM packs q/k/v, so a layer with a
  q LoRA but no k/v LoRA is untested on the scorer. The Kaggle eval run is the check; if vLLM
  rejects the adapter, retrain with `keys` limited to o_proj + mlp.
- The scorer image and 4xL4 TP were not part of the public kit's check (it ran 31B on one A100).
- Sweep scale 0.5 / 1.0 at inference (PLAN: alpha 8 vs 16): edit `lora_alpha` in adapter_config.json.

## LoRA v3 (Nov 14): on-policy, as served, gentle
Why v1/v2 failed (Kaggle traces, re-read Nov 14): not vLLM. v2's tool calls were well-formed; it
(1) never ended a session (327 submit_patch calls in 24 tasks: `tool_steps_only` removed every final
text turn) and (2) explored without editing (it copied 31B's long exploration under a prompt that asks
for something else, at scale 1.0 / lr 1e-4 / 900 updates). `extract_sft.py` also split one model call
into several assistant messages (thinking / text / tool-call trace steps), the source of v1's empty turns.

v3 changes all three:
| | v1/v2 | v3 |
|---|---|---|
| data | 31B runs rewritten into our prompt (`convert_kit.py`, `extract_sft.py`) | E4B's own resolved runs, recorded at the server boundary (`kaggle/runner.py` -> requests.jsonl) |
| rendering | our template call on rebuilt messages | `tools/build_rft.py`: kept only if the prompt has exactly the served `prompt_tokens`; token ids stored |
| final turn | dropped | kept (the turn that ends a session) |
| strength | scale 1.0, lr 1e-4, 900 single updates | scale 0.5, lr 5e-5, 2 epochs, accumulation 8 (`tools/mlx_lora_e4b_rft.yaml`) |
| Mac check | single-step format only | `tools/mlx_tests/rft_smoke.py`: step type vs the served run, incl. "call instead of the final text" |

Steps:
1. Kaggle: `kaggle/collect-e4b` (79 sound tasks outside panel24, 2 rounds, 4 at a time) -> runs/g4-collect-e4b.
2. Cloud or Mac: `python3 tools/build_rft.py TOKENIZER_DIR data/rft runs/g4-collect-e4b [more runs]`
   (needs `tokenizers`, `jinja2`; TOKENIZER_DIR = tokenizer.json, tokenizer_config.json, chat_template.jinja of
   google/gemma-4-E4B-it-qat-w4a16-ct). Check `drop_not_as_served` is ~0.
3. Mac: `python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b_rft.yaml`, then
   `python3 tools/mlx_tests/rft_smoke.py adapters/e4b_rft`. Export the final adapter (not best/):
   `python3 tools/mlx_to_peft.py adapters/e4b_rft adapters/e4b_rft_peft/e4b_rft`.
4. Kaggle panel24 (held out: no panel task is in the data): keep only at >= 7/24 (base 4/24).
