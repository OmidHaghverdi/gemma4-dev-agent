"""Export an mlx-lm LoRA adapter to the PEFT layout the competition harness serves with vLLM.

usage: python3 tools/mlx_to_peft.py ADAPTER_DIR OUT_DIR [--weights 0300_adapters.safetensors]
           [--base google/gemma-4-E4B-it]

ADAPTER_DIR is mlx-lm's --adapter-path (adapter_config.json + adapters.safetensors or a
checkpoint named with --weights). OUT_DIR gets adapter_model.safetensors + adapter_config.json;
put it at <submission>/adapters/<name>/ and set `adapter: <name>` in agent.yaml
(tools/make_variant.py --adapter does both).

Mapping (mlx LoRALinear: y += scale * (x @ lora_a) @ lora_b, lora_a (in, r), lora_b (r, out);
PEFT: y += (alpha / r) * x @ A.T @ B.T, A (r, in), B (out, r)):
  language_model.model.layers.N.<mod>.lora_a -> base_model.model.model.language_model.layers.N.<mod>.lora_A.weight = lora_a.T
  language_model.model.layers.N.<mod>.lora_b -> ...lora_B.weight = lora_b.T,   lora_alpha = scale * r
Key names follow the public kit's adapter that passed a served-output check on the official
vLLM stack (31B, example_adapter_tensor_audit.csv). Uses mlx when installed (bf16-safe), else
safetensors + numpy (fp16/fp32 only).
"""
import json
import os
import re
import sys

PREFIX_IN = "language_model.model.layers."
PREFIX_OUT = "base_model.model.model.language_model.layers."
KEY = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)\.lora_([ab])$")


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load(path):
    try:
        import mlx.core as mx
        return mx.load(path), "mlx"
    except ImportError:
        from safetensors.numpy import load_file
        return load_file(path), "numpy"


def save(tensors, path, backend):
    if backend == "mlx":
        import mlx.core as mx
        if hasattr(mx, "contiguous"):  # same strided-view concern as below
            tensors = {k: mx.contiguous(v) for k, v in tensors.items()}
        mx.save_safetensors(path, tensors, metadata={"format": "pt"})
    else:
        import numpy as np
        from safetensors.numpy import save_file
        # .T is a strided view; safetensors would write the untransposed buffer.
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, path, metadata={"format": "pt"})


def main():
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    lp = cfg["lora_parameters"]
    rank, scale = int(lp["rank"]), float(lp["scale"])
    weights, backend = load(os.path.join(src, opt("--weights", "adapters.safetensors")))

    tensors, modules, layers = {}, set(), set()
    for k, v in weights.items():
        m = KEY.match(k)
        if not m:
            sys.exit(f"unexpected adapter key {k!r}: only language-model LoRA layers are supported")
        layer, mod, ab = m.groups()
        if v.shape[{"a": 1, "b": 0}[ab]] != rank:
            sys.exit(f"{k}: shape {tuple(v.shape)} does not have rank {rank} on the expected axis")
        name = f"{PREFIX_OUT}{layer}.{mod}.lora_{ab.upper()}.weight"
        tensors[name] = v.T
        modules.add(mod.rsplit(".", 1)[-1])
        layers.add(int(layer))
    pairs = {k.rsplit(".lora_", 1)[0] for k in tensors}
    for p in pairs:
        if f"{p}.lora_A.weight" not in tensors or f"{p}.lora_B.weight" not in tensors:
            sys.exit(f"{p}: lora_A/lora_B pair incomplete")

    os.makedirs(out, exist_ok=True)
    save(tensors, os.path.join(out, "adapter_model.safetensors"), backend)
    peft = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "base_model_name_or_path": opt("--base", "google/gemma-4-E4B-it"),
        "r": rank, "lora_alpha": scale * rank, "lora_dropout": 0.0, "bias": "none",
        "target_modules": sorted(modules), "modules_to_save": None,
        "fan_in_fan_out": False, "inference_mode": True,
    }
    with open(os.path.join(out, "adapter_config.json"), "w") as f:
        json.dump(peft, f, indent=2)
    size = os.path.getsize(os.path.join(out, "adapter_model.safetensors"))
    print(f"{len(pairs)} LoRA pairs over {len(layers)} layers, modules {sorted(modules)}, r={rank}, "
          f"alpha={scale * rank:g}, {size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
