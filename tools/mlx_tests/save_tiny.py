import sys, json, shutil, os; sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models import gemma4
cfg_path, _, tok_dir, out = sys.argv[1:5]
c = json.load(open(cfg_path)); t = dict(c["text_config"])
t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_kv_shared_layers=2, num_attention_heads=2,
         num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8,
         layer_types=(["sliding_attention"]*2+["full_attention"])*2)
c = {k: v for k, v in c.items() if k not in ("quantization", "quantization_config")}; c["text_config"] = t
m = gemma4.Model(gemma4.ModelArgs.from_dict(c)); mx.eval(m.parameters())
os.makedirs(out, exist_ok=True)
mx.save_safetensors(os.path.join(out, "model.safetensors"), dict(tree_flatten(m.parameters())))
json.dump(c, open(os.path.join(out, "config.json"), "w"))
for f in os.listdir(tok_dir):
    if f.startswith("tokenizer") or f.endswith(".jinja"): shutil.copy(os.path.join(tok_dir, f), out)
print("saved", out)
