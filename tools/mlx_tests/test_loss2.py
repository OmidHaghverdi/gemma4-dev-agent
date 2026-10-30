import sys; sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[3])
import json, mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from tiny import tiny
import tiny as T
from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_train_lora import target_loss_and_grad
KEYS = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]

def build(vocab=512):
    import json as j
    m = tiny(sys.argv[1]) if vocab == 512 else None
    if m is None:
        c = j.load(open(sys.argv[1])); t = dict(c["text_config"])
        t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_kv_shared_layers=2, num_attention_heads=2,
                 num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8, vocab_size=vocab,
                 vocab_size_per_layer_input=512, sliding_window=8, layer_types=(["sliding_attention"]*2+["full_attention"])*2)
        c = {k: v for k, v in c.items() if k != "quantization"}; c["text_config"] = t
        from mlx_lm.models import gemma4
        m = gemma4.Model(gemma4.ModelArgs.from_dict(c)); mx.eval(m.parameters())
    m.freeze(); linear_to_lora_layers(m, len(m.layers), {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": KEYS})
    m.update(tree_unflatten([(k, mx.random.normal(v.shape) * 0.05) for k, v in tree_flatten(m.trainable_parameters())]))
    mx.eval(m.parameters()); return m

mx.random.seed(1); m = build()
tok = mx.random.randint(0, 512, (1, 41)); offset, L = 13, 41
(la, _), ga = nn.value_and_grad(m, default_loss)(m, tok, mx.array([[offset, L]]))
lb, _, gb = target_loss_and_grad(m, tok, offset - 1, 7); lb = mx.array(lb)
A, B = dict(tree_flatten(ga)), dict(tree_flatten(gb))
print(f"non-zero LoRA: loss {la.item():.6f} vs {lb.item():.6f}; max grad diff {max(float(mx.abs(A[k]-B[k]).max()) for k in A):.2e}; max |grad| {max(float(mx.abs(A[k]).max()) for k in A):.2e}")

# the layer-by-layer backward in small token chunks/attention blocks (6 chunks, window 8), and the old
# single-graph backward
for kw in ({"block": 8}, {"block": 5}, {"layerwise": False}):
    lc, _, gc = target_loss_and_grad(m, tok, offset - 1, 7, **kw); C = dict(tree_flatten(gc))
    print(f"{kw}: loss {lc:.6f}; max grad diff vs mlx-lm {max(float(mx.abs(A[k]-C[k]).max()) for k in A):.2e}")
