"""Memory-lean LoRA training for Gemma 4 E4B on Apple silicon (replaces `mlx_lm.lora` for us).

usage: python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml [--iters N] [--max-seq-length N]
           [--steps-per-eval N] [--val-batches N] [--chunk 256] [--attn-block 1024] [--longest-first]

--longest-first is the memory probe: it trains on the longest examples first, prints every
iteration with the peak memory since the previous line, and saves no adapter. Examples longer than
--max-seq-length are skipped, not truncated.
--attn-block: blockwise attention (tools/mlx_chunked_attention.py); 0 = mlx's fused attention, whose
gradient holds full length x length scores (the 16k probe peaked at 138-149 GB with it).

Why not `mlx_lm.lora`: its loss builds logits for every position, (tokens x 262,144 vocab) in fp32
plus their gradient: ~4 GB per 1k tokens, so even 4k-token steps ran out of the Mac's ~18 GB GPU
budget. Each example here trains only its last assistant turn (mask_prompt), so this loss runs the
backbone, keeps hidden states only for the target tokens, and runs the vocabulary projection
eagerly in chunks (--chunk tokens at a time), then backpropagates dL/dhidden into the LoRA weights.
Layers are gradient-checkpointed as in mlx-lm. Loss and gradients match mlx-lm's default loss
(checked on a tiny Gemma 4 on CPU). Data and adapters use mlx-lm's formats, so
`mlx_lm.generate --adapter-path` and tools/mlx_to_peft.py work on the output.
"""
import argparse
import json
import math
import os
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import yaml
from mlx.utils import tree_flatten
from mlx_lm.tuner.datasets import ChatDataset
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load

import mlx_chunked_attention


def peak_gb(reset=True):
    """Peak memory since the last call (GB)."""
    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    gb = get() / 1e9
    if reset:
        (getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory)()
    return gb


def text_model(model):
    """The gemma4_text.Model inside the multimodal wrapper (or the model itself)."""
    return getattr(model, "language_model", model)


def _chunk_ce(lm, h, t):
    """Summed cross-entropy of hidden states h against targets t (Gemma 4 head + softcap)."""
    logits = lm.model.embed_tokens.as_linear(h) if lm.tie_word_embeddings else lm.lm_head(h)
    if lm.final_logit_softcapping is not None:
        cap = lm.final_logit_softcapping
        logits = mx.tanh(logits / cap) * cap
    return nn.losses.cross_entropy(logits, t).astype(mx.float32).sum()


def target_loss_and_grad(model, tokens, start, chunk, grad=True):
    """Mean cross-entropy over targets[start:] and its LoRA gradients, equal to mlx-lm's masked
    default loss (target j, predicting tokens[j + 1], is trained when j >= start = offset - 1).

    MLX is lazy: a summed graph over all chunks keeps every chunk's logits alive at once, so the
    vocabulary head runs eagerly chunk by chunk here, giving the loss and dL/dhidden with one chunk
    of logits in memory. The LoRA gradients then come from one backward pass of the surrogate
    sum(hidden * dL/dhidden), whose gradient equals the true one (chain rule). Cost: one extra
    forward pass. Returns (loss, n_targets, grads or None).
    """
    lm = text_model(model)
    inputs, targets = tokens[:, :-1], tokens[:, 1:][:, start:]
    hidden = lm.model(inputs)[:, start:, :]
    mx.eval(hidden)
    n = targets.shape[1]
    total, g_parts = 0.0, []
    for i in range(0, n, chunk):
        h, t = hidden[:, i:i + chunk, :], targets[:, i:i + chunk]
        if grad:
            l, g = mx.value_and_grad(lambda x: _chunk_ce(lm, x, t))(h)
            mx.eval(l, g)
            g_parts.append(g)
        else:
            l = _chunk_ce(lm, h, t)
            mx.eval(l)
        total += l.item()
    if not grad:
        return total / n, n, None
    g_hidden = (mx.concatenate(g_parts, axis=1) / n).astype(hidden.dtype)
    del hidden, g_parts

    def surrogate(m):
        h = text_model(m).model(inputs)[:, start:, :]
        return (h * g_hidden).astype(mx.float32).sum()

    _, grads = nn.value_and_grad(model, surrogate)(model)
    return total / n, n, grads


def load_split(path, tokenizer, max_len):
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    ds = ChatDataset(rows, tokenizer, mask_prompt=True)
    out, skipped = [], 0
    for i in range(len(rows)):
        tokens, offset = ds.process(rows[i])
        if len(tokens) > max_len or offset >= len(tokens):
            skipped += 1
            continue
        out.append((tokens, offset))
    return out, skipped


def save(model, cfg, path, it=None):
    os.makedirs(path, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(os.path.join(path, "adapters.safetensors"), weights)
    if it is not None:
        mx.save_safetensors(os.path.join(path, f"{it:07d}_adapters.safetensors"), weights)
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump({"fine_tune_type": "lora", "num_layers": cfg["num_layers"],
                   "lora_parameters": cfg["lora_parameters"], "model": cfg["model"]}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    for k in ("iters", "max_seq_length", "steps_per_eval", "val_batches", "save_every"):
        ap.add_argument("--" + k.replace("_", "-"), type=int)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--attn-block", type=int, default=1024)
    ap.add_argument("--longest-first", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for k, v in vars(args).items():
        if v is not None and k not in ("config", "chunk", "attn_block", "longest_first"):
            cfg[k] = v
    random.seed(cfg.get("seed", 0))
    mx.random.seed(cfg.get("seed", 0))

    # A re-downloaded model silently loses sft_to_mlx.py --patch-template, and then every prompt
    # is rendered with thinking off, unlike vLLM serving. Refuse to train on that.
    tpl = os.path.join(cfg["model"], "chat_template.jinja")
    if os.path.exists(tpl) and "enable_thinking | default(true)" not in open(tpl).read():
        raise SystemExit(f"{tpl} defaults to thinking off. Run tools/sft_to_mlx.py ... --patch-template "
                         "(or rebuild the data with it) before training.")
    model, tokenizer = load(cfg["model"])
    model.freeze()
    n_layers = len(model.layers) if cfg["num_layers"] == -1 else cfg["num_layers"]
    cfg["num_layers"] = n_layers
    linear_to_lora_layers(model, n_layers, cfg["lora_parameters"])
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"LoRA parameters: {n_train / 1e6:.2f} M over {n_layers} layers", flush=True)
    if cfg.get("grad_checkpoint", True):
        grad_checkpoint(model.layers[0])
    if args.attn_block:
        window = mlx_chunked_attention.enable(model, args.attn_block)
        print(f"blockwise attention: {args.attn_block}-query blocks, sliding window {window}", flush=True)

    max_len = cfg["max_seq_length"]
    train, skip_t = load_split(os.path.join(cfg["data"], "train.jsonl"), tokenizer, max_len)
    valid, skip_v = load_split(os.path.join(cfg["data"], "valid.jsonl"), tokenizer, max_len)
    print(f"train {len(train)} (skipped {skip_t} > {max_len} tokens), valid {len(valid)} (skipped {skip_v})",
          flush=True)
    if not train:
        raise SystemExit(f"no training example fits {max_len} tokens; raise --max-seq-length")

    opt = optim.Adam(learning_rate=cfg["learning_rate"])
    chunk = args.chunk

    def evaluate():
        model.eval()
        n = len(valid) if cfg["val_batches"] == -1 else min(len(valid), cfg["val_batches"])
        tot = toks = 0.0
        for tokens, offset in valid[:n]:
            l, k, _ = target_loss_and_grad(model, mx.array([tokens]), offset - 1, chunk, grad=False)
            tot += l * k
            toks += k
        model.train()
        return tot / max(toks, 1)

    adapter_path = cfg["adapter_path"]
    best = math.inf
    model.train()
    order, pos = list(range(len(train))), len(train)
    if args.longest_first:
        order.sort(key=lambda i: -len(train[i][0]))
        pos = 0
    probe = args.longest_first
    report_every = 1 if probe else cfg.get("steps_per_report", 10)
    peak_gb()
    t0, seen, run_loss, run_n = time.perf_counter(), 0, 0.0, 0
    for it in range(1, cfg["iters"] + 1):
        if valid and (it == 1 or it % cfg["steps_per_eval"] == 0 or it == cfg["iters"]):
            vl = evaluate()
            print(f"iter {it}: val loss {vl:.4f}, peak mem {peak_gb():.1f} GB", flush=True)
            if vl < best and not probe:
                best = vl
                save(model, cfg, os.path.join(adapter_path, "best"))
        if pos >= len(order):
            random.shuffle(order)
            pos = 0
        tokens, offset = train[order[pos]]
        pos += 1
        l, k, grads = target_loss_and_grad(model, mx.array([tokens]), offset - 1, chunk)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        run_loss += l
        run_n += 1
        seen += len(tokens)
        if it % report_every == 0 or it == 1:
            dt = time.perf_counter() - t0
            print(f"iter {it}: train loss {run_loss / run_n:.4f}, {seen / dt:.0f} tok/s, "
                  f"peak mem {peak_gb():.1f} GB, last len {len(tokens)}", flush=True)
            run_loss, run_n = 0.0, 0
        if it % cfg["save_every"] == 0 and not probe:
            save(model, cfg, adapter_path, it)
    if probe:
        print("probe done (no adapter saved)", flush=True)
        return
    save(model, cfg, adapter_path, cfg["iters"])
    print(f"done; best val loss {best:.4f} -> {adapter_path}/best", flush=True)


if __name__ == "__main__":
    main()
