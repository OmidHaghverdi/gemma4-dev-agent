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
does work on Gemma 4 (checked). The second cost was attention: mlx's fused attention keeps full
length x length scores in its gradient, so the first Mac probe peaked at 138-149 GB for 15.5-16.2k
tokens (swap; ~100 tok/s). `tools/mlx_chunked_attention.py` runs attention in checkpointed blocks of
1,024 queries, and sliding-window layers (5 of 6 in E4B) only see their 512-key window: on a tiny
Gemma 4 at 4k tokens, 4.55 GB -> 1.38 GB with the same loss and gradients (to 2e-7).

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
4. Memory probe, longest examples first (prints peak memory per iteration):
   ```
   python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml --iters 3 --longest-first \
       --max-seq-length 16384 --steps-per-eval 1000 --val-batches 2
   ```
   Each line shows the peak since the previous line; the probe saves no adapter. If it fits under
   ~17 GB, set `max_seq_length: 16384` in the config; if not, try 12288 (default), then 8192, or
   `--attn-block 512`. Then a short smoke test: `... --iters 20 --steps-per-eval 10 --val-batches 5`.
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
