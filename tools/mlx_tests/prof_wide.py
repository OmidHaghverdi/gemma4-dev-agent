"""Peak memory of one training step at the real E4B widths (hidden 2560, MLP 10240, head_dim 256/512,
PLE 256, window 512, real 262k vocabulary) with few layers, fp32, on CPU.
usage: prof_wide.py E4B_CONFIG tools LAYERS(3|6|12) TOKENS lw|graph [GRADS.npz]
lw = layer-by-layer backward (the trainer), graph = one autograd pass with checkpointed layers (old)."""
import sys, json, time; sys.path.insert(0, sys.argv[2])
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import gemma4
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
import mlx_chunked_attention as ca
from mlx_train_lora import target_loss_and_grad
cfg, _, NL, L, MODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
c = json.load(open(cfg)); t = dict(c["text_config"])
types = {3: ["sliding_attention"]*2 + ["full_attention"], 6: (["sliding_attention"]*2 + ["full_attention"])*2,
         12: (["sliding_attention"]*5 + ["full_attention"])*2}[NL]
t.update(num_hidden_layers=NL, num_kv_shared_layers=NL // 2 if NL > 3 else 0, vocab_size=1024,  # (ignored: the head keeps the 262k vocabulary)
         vocab_size_per_layer_input=1024, layer_types=types)
c = {k: v for k, v in c.items() if k not in ("quantization", "quantization_config")}; c["text_config"] = t
mx.random.seed(0)
m = gemma4.Model(gemma4.ModelArgs.from_dict(c)); mx.eval(m.parameters()); m.freeze()
linear_to_lora_layers(m, NL, {"rank": 16, "scale": 1.0, "dropout": 0.0, "keys": ["self_attn.q_proj","self_attn.k_proj",
    "self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]})
mx.eval(m.parameters()); grad_checkpoint(m.layers[0]); ca.enable(m, 1024)
w = mx.get_active_memory() / 1e9
tok = mx.random.randint(0, 1024, (1, L + 1)); mx.eval(tok)
mx.clear_cache(); mx.reset_peak_memory(); t0 = time.time()
l, n, g = target_loss_and_grad(m, tok, L - 256, 256, layerwise=MODE == "lw"); mx.eval(g)
pk = mx.get_peak_memory() / 1e9
if len(sys.argv) > 6:
    mx.savez(sys.argv[6], **dict(tree_flatten(g)))
print(f"layers={NL} L={L} {MODE}: loss {l:.6f}, peak above weights {pk - w:.2f} GB, {time.time()-t0:.0f}s", flush=True)
