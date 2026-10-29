import sys, json; sys.path.insert(0, sys.argv[2])
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import gemma4
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
import mlx_chunked_attention as ca
c = json.load(open(sys.argv[1])); t = dict(c["text_config"])
t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_kv_shared_layers=2, num_attention_heads=8,
         num_key_value_heads=2, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8, vocab_size=512,
         vocab_size_per_layer_input=512, sliding_window=64, layer_types=(["sliding_attention"]*2+["full_attention"])*2)
c = {k: v for k, v in c.items() if k not in ("quantization", "quantization_config")}; c["text_config"] = t
m = gemma4.Model(gemma4.ModelArgs.from_dict(c)); mx.eval(m.parameters()); m.freeze()
linear_to_lora_layers(m, 6, {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
grad_checkpoint(m.layers[0]); ca.enable(m, block=256)
lm = m.language_model
for L in (2048, 4096):
    tok = mx.random.randint(0, 512, (1, L))
    mx.clear_cache(); mx.reset_peak_memory(); mx.eval(lm.model(tok)); fwd = mx.get_peak_memory()/1e9
    g_h = mx.random.normal((1, L, 64))
    def sur(mm): return (mm.language_model.model(tok) * g_h).sum()
    mx.clear_cache(); mx.reset_peak_memory(); _, g = nn.value_and_grad(m, sur)(m); mx.eval(g); bwd = mx.get_peak_memory()/1e9
    q = mx.random.normal((1, 8, L, 32)); k = mx.random.normal((1, 2, L, 32))
    f = ca.make_blockwise(256, 64)
    mx.clear_cache(); mx.reset_peak_memory()
    gq = mx.grad(lambda q, k: f(q, k, k, None, 1.0, "causal").sum(), argnums=(0, 1))(q, k); mx.eval(gq); att = mx.get_peak_memory()/1e9
    mx.clear_cache(); mx.reset_peak_memory()
    gq = mx.grad(lambda q, k: mx.fast.scaled_dot_product_attention(q, k, k, scale=1.0, mask="causal").sum(), argnums=(0, 1))(q, k); mx.eval(gq); att0 = mx.get_peak_memory()/1e9
    print(f"L={L}: forward {fwd:.2f} GB, forward+backward {bwd:.2f} GB, full-attn layer grad: blockwise {att:.2f} GB vs fused {att0:.2f} GB")
