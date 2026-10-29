# CPU tests for the Mac LoRA trainer (tiny Gemma 4, real E4B layout)

Run on Linux/CPU with MLX's CPU build; nothing here needs a Mac.
```
python3 -m venv /tmp/mlxenv && /tmp/mlxenv/bin/pip install "mlx[cpu]" "mlx-lm==0.32.2"
curl -sL -o /tmp/e4b_config.json https://huggingface.co/mlx-community/gemma-4-E4B-it-qat-4bit/resolve/main/config.json
/tmp/mlxenv/bin/python tools/mlx_tests/test_loss2.py /tmp/e4b_config.json tools/mlx_tests tools   # loss/grad == mlx-lm
/tmp/mlxenv/bin/python tools/mlx_tests/test_attn.py  /tmp/e4b_config.json tools                    # blockwise attention
/tmp/mlxenv/bin/python tools/mlx_tests/prof.py      /tmp/e4b_config.json tools                    # memory profile
```
`tiny.py` builds the shrunk model; `save_tiny.py CONFIG tools/mlx_tests TOKENIZER_DIR OUT` writes a model
dir (with a Gemma 4 tokenizer + patched chat template) for an end-to-end `tools/mlx_train_lora.py` run.
Peak memory on CPU (`mx.get_peak_memory`) shows trends; absolute numbers differ from Metal.
