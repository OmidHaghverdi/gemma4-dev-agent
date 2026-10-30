import sys, json; sys.path.insert(0, sys.argv[2])
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import gemma4
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_train_lora import target_loss_and_grad
import mlx_chunked_attention as ca
c = json.load(open(sys.argv[1])); t = dict(c["text_config"])
t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_kv_shared_layers=2, num_attention_heads=8,
         num_key_value_heads=2, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8, vocab_size=512,
         vocab_size_per_layer_input=512, sliding_window=64, layer_types=(["sliding_attention"]*2+["full_attention"])*2)
c = {k: v for k, v in c.items() if k not in ("quantization", "quantization_config")}; c["text_config"] = t
mx.random.seed(0)
m = gemma4.Model(gemma4.ModelArgs.from_dict(c)); mx.eval(m.parameters()); m.freeze()
linear_to_lora_layers(m, 6, {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.down_proj"]})
m.update(tree_unflatten([(k, mx.random.normal(v.shape) * 0.05) for k, v in tree_flatten(m.trainable_parameters())]))
mx.eval(m.parameters()); grad_checkpoint(m.layers[0])
for L in (2048, 4096):  # (the original path needs > 15 GB at 8k)
    tok = mx.random.randint(0, 512, (1, L + 1)); start = L - 200
    res = {}
    # original: mlx fused attention, one autograd graph over checkpointed layers (mlx-lm's way);
    # blockwise: the trainer (token chunks / query blocks of 256, layer-by-layer backward)
    for name in ("original", "blockwise"):
        ca.disable()
        mx.clear_cache(); mx.reset_peak_memory()
        l, n, g = target_loss_and_grad(m, tok, start, 256, layerwise=name != "original", block=256); mx.eval(g)
        res[name] = (l, dict(tree_flatten(g)), mx.get_peak_memory() / 1e9)
    (la, A, pa), (lb, B, pb) = res["original"], res["blockwise"]
    d = max(float(mx.abs(A[k] - B[k]).max()) for k in A); gmax = max(float(mx.abs(A[k]).max()) for k in A)
    print(f"L={L}: loss {la:.6f} vs {lb:.6f}; max grad diff {d:.1e} (max |grad| {gmax:.1e}); peak {pa:.2f} GB -> {pb:.2f} GB")
