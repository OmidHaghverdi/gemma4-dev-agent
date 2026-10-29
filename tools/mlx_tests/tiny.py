"""Build a tiny Gemma 4 (E4B layout, shrunk) for CPU tests."""
import json, sys
import mlx.core as mx
from mlx_lm.models import gemma4

def tiny(cfg_path, layers=6, shared=2):
    c = json.load(open(cfg_path))
    t = dict(c["text_config"])
    t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_kv_shared_layers=shared,
             num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=32,
             hidden_size_per_layer_input=8, vocab_size=512, vocab_size_per_layer_input=512, sliding_window=8,
             layer_types=(["sliding_attention"] * 2 + ["full_attention"]) * (layers // 3))
    c = {k: v for k, v in c.items() if k != "quantization"}
    c["text_config"] = t
    mx.random.seed(0)
    m = gemma4.Model(gemma4.ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    return m
