# CPU tests for the Mac LoRA trainer (tiny Gemma 4, real E4B layout)

Run on Linux/CPU with MLX's CPU build; nothing here needs a Mac.
```
python3 -m venv /tmp/mlxenv && /tmp/mlxenv/bin/pip install "mlx[cpu]" "mlx-lm==0.32.2"
curl -sL -o /tmp/e4b_config.json https://huggingface.co/mlx-community/gemma-4-E4B-it-qat-4bit/resolve/main/config.json
/tmp/mlxenv/bin/python tools/mlx_tests/test_loss2.py /tmp/e4b_config.json tools/mlx_tests tools   # loss/grad == mlx-lm
/tmp/mlxenv/bin/python tools/mlx_tests/test_attn.py  /tmp/e4b_config.json tools                    # blockwise attention
/tmp/mlxenv/bin/python tools/mlx_tests/prof.py      /tmp/e4b_config.json tools                    # memory profile
# real E4B widths, 3/6 layers (5 GB of fp32 weights; ~2-8 min per run)
/tmp/mlxenv/bin/python tools/mlx_tests/prof_wide.py /tmp/e4b_config.json tools 6 4096 lw
```
MLX's Linux CPU wheel links the reference BLAS (~1 GFLOP/s, a 2560x10240 matmul takes 24 s). Install
OpenBLAS and preload it for a ~100x speed-up in fp32 (bf16 stays slow):
`apt-get install libopenblas0-pthread; export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libopenblas.so.0`.
`tiny.py` builds the shrunk model; `save_tiny.py CONFIG tools/mlx_tests TOKENIZER_DIR OUT` writes a model
dir (with a Gemma 4 tokenizer + patched chat template) for an end-to-end `tools/mlx_train_lora.py` run.
Peak memory on CPU (`mx.get_peak_memory`) shows trends; absolute numbers differ from Metal.
