"""Memory-lean LoRA training for Gemma 4 E4B on Apple silicon (replaces `mlx_lm.lora` for us).

usage: python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml [--iters N] [--max-seq-length N]
           [--steps-per-eval N] [--val-batches N] [--chunk 256] [--attn-block 1024] [--longest-first]

--longest-first is the memory probe: it trains on the longest examples first, prints every
iteration with the peak memory since the previous line, and saves no adapter. Examples longer than
--max-seq-length are skipped, not truncated.
--attn-block: query block of the attention core and token chunk of the layer-by-layer backward
(default 1024; lower = less memory, slower). 0 = one chunk (the whole example).

Why not `mlx_lm.lora`: its loss builds logits for every position, (tokens x 262,144 vocab) in fp32
plus their gradient: ~4 GB per 1k tokens, so even 4k-token steps ran out of the Mac's ~18 GB GPU
budget. Each example here trains only its last assistant turn (mask_prompt), so this loss runs the
backbone, keeps hidden states only for the target tokens, and runs the vocabulary projection
eagerly in chunks (--chunk tokens at a time), then backpropagates dL/dhidden into the LoRA weights
one decoder layer at a time (recomputed from its stored input, in token chunks around a blockwise
attention core), so memory holds the 42 layer inputs plus one chunk of one layer. Loss and gradients
match mlx-lm's default loss (checked on a tiny Gemma 4 on CPU: tools/mlx_tests/). Data and adapters
use mlx-lm's formats, so `mlx_lm.generate --adapter-path` and tools/mlx_to_peft.py work on the output.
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
from mlx.utils import tree_flatten, tree_map, tree_map_with_path, tree_unflatten
from mlx_lm.tuner.datasets import ChatDataset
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


# One gemma4_text.DecoderLayer (mlx-lm 0.32.2, dense, no KV cache) split at the attention core:
# everything before and after it works token by token, so its backward can run in token chunks.
# tools/mlx_tests/test_loss2.py checks the split against mlx-lm's own model and loss.
def _stage_qkv(layer, x, pos, own_kv):
    """Input norm -> rotated queries (and keys/values when the layer has its own), for the tokens
    of x, which start at position pos."""
    a = layer.self_attn
    B, L, _ = x.shape
    h = layer.input_layernorm(x)
    q = a.q_norm(a.q_proj(h).reshape(B, L, a.n_heads, a.head_dim))
    out = [a.rope(q.transpose(0, 2, 1, 3), offset=pos)]
    if own_kv:
        k = a.k_proj(h).reshape(B, L, a.n_kv_heads, a.head_dim)
        v = k if a.use_k_eq_v else a.v_proj(h).reshape(B, L, a.n_kv_heads, a.head_dim)
        out += [a.rope(a.k_norm(k).transpose(0, 2, 1, 3), offset=pos), a.v_norm(v).transpose(0, 2, 1, 3)]
    return out


def _stage_out(layer, x, o, pli):
    """Attention output (B, L, heads * head_dim) and the layer input x -> layer output."""
    h = x + layer.post_attention_layernorm(layer.self_attn.o_proj(o))
    h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
    if layer.per_layer_input_gate is not None and pli is not None:
        g = nn.gelu_approx(layer.per_layer_input_gate(h)) * pli
        h = h + layer.post_per_layer_input_norm(layer.per_layer_projection(g))
    if layer.layer_scalar is not None:
        h = h * layer.layer_scalar
    return h


def _attn_blocks(layer, L, block, window):
    """(start, end, first key, mask) per query block: all earlier keys, or the sliding window."""
    win = window if layer.self_attn.is_sliding else None
    for s in range(0, L, block):
        e = min(s + block, L)
        lo = 0 if win is None else max(0, s - win + 1)
        yield s, e, lo, mlx_chunked_attention._block_mask(s, e, lo, win)


def _qkv_o(layer, x, kv, block, window):
    """q, k, v (B, heads, L, head_dim) and the attention output (B, L, heads * head_dim), evaluated
    in token chunks / query blocks. kv: the earlier layer's keys/values for KV-shared layers."""
    a, (B, L, _) = layer.self_attn, x.shape
    parts = []
    for s in range(0, L, block):
        parts.append(_stage_qkv(layer, x[:, s:s + block], s, kv is None))
        mx.eval(parts[-1])
    q = mx.concatenate([p[0] for p in parts], axis=2)
    k, v = kv if kv is not None else [mx.concatenate([p[j] for p in parts], axis=2) for j in (1, 2)]
    del parts
    mx.eval(q, k, v)
    o = []
    for s, e, lo, m in _attn_blocks(layer, L, block, window):
        o.append(mx.fast.scaled_dot_product_attention(q[:, :, s:e], k[:, :, lo:e], v[:, :, lo:e],
                                                      scale=a.scale, mask=m))
        mx.eval(o[-1])
    o = mx.concatenate(o, axis=2).transpose(0, 2, 1, 3).reshape(B, L, -1)
    mx.eval(o)
    return q, k, v, o


def recorded_forward(lm, inputs, block, keep=True):
    """Eager forward of the backbone, each decoder layer in token chunks / query blocks (the same
    stages as layerwise_backward), so no full-length MLP activation is ever built. mlx-lm's model
    loop still does the embeddings, per-layer inputs and KV sharing. keep: also return each layer's
    inputs for layerwise_backward. Returns (last layer output before the final norm, records)."""
    layers, window = lm.model.layers, lm.args.sliding_window
    cls = type(layers[0])
    current = cls.__call__
    records, last = [], []

    def staged(layer, x, mask=None, cache=None, per_layer_input=None, shared_kv=None, offset=None):
        assert cache is None and not offset and not layer.enable_moe, "training forward: no KV cache, dense"
        L = x.shape[1]
        _, k, v, o = _qkv_o(layer, x, shared_kv, block, window)
        h = []
        for s in range(0, L, block):
            pli = None if per_layer_input is None else per_layer_input[:, s:s + block]
            h.append(_stage_out(layer, x[:, s:s + block], o[:, s:s + block], pli))
            mx.eval(h[-1])
        h = mx.concatenate(h, axis=1)
        mx.eval(h)
        if keep:
            records.append({"x": x, "pli": per_layer_input, "kv": shared_kv})
        last[:] = [h]
        return h, (k, v), 0

    cls.__call__ = staged
    try:
        lm.model(inputs)  # the final norm is applied by the caller
    finally:
        cls.__call__ = current
    assert len(records) == (len(layers) if keep else 0)
    return last[0], records


def _vjp_params(layer, names, vals, f, primals, cot):
    """mx.vjp of f(*primals) with respect to the layer's LoRA weights and the primals."""
    n = len(vals)

    def fn(*p):
        layer.update(tree_unflatten(list(zip(names, p[:n]))))
        return f(*p[n:])

    _, vj = mx.vjp(fn, vals + primals, cot)
    layer.update(tree_unflatten(list(zip(names, vals))))  # drop the traced copies
    return vj[:n], vj[n:]


def layerwise_backward(model, records, h_last, start, g_hidden, block=1024):
    """LoRA gradients of sum(norm(h_last)[:, start:] * g_hidden), one decoder layer at a time.

    The same chain rule as one autograd pass over the whole model, but evaluated in a fixed order
    with bounded memory. One autograd graph over all layers (even with mx.checkpoint on every
    layer) let MLX keep far more alive (docs/MAC_LORA.md). Here each layer is recomputed from its
    recorded input and differentiated in three evaluated stages: the token-wise part after the
    attention core (o_proj, norms, MLP, per-layer input) in chunks of `block` tokens, the attention
    core in blocks of `block` queries (sliding layers only see their window), then the token-wise
    part before it (q/k/v) in chunks. KV-shared layers (the last ones in Gemma 4 reuse an earlier
    layer's keys/values) send their key/value gradients back to the producing layer, which comes
    later in this loop.
    """
    lm = text_model(model)
    layers, prev, window = lm.model.layers, lm.model.previous_kvs, lm.args.sliding_window
    _, (dh,) = mx.vjp(lambda h: [lm.model.norm(h)[:, start:]], [h_last], [g_hidden])
    mx.eval(dh)
    dkv, flat = {}, {}
    full = [k for k, _ in tree_flatten(model.trainable_parameters())]
    # parameter path prefix of the decoder layers, e.g. "language_model.model.layers."
    i0 = next(i for i, l in enumerate(layers) if tree_flatten(l.trainable_parameters()))
    n0 = f"{i0}." + tree_flatten(layers[i0].trainable_parameters())[0][0]
    pre = next(k for k in full if k.endswith(".layers." + n0))[:-len(n0)]
    for i in reversed(range(len(layers))):
        r, layer, a = records[i], layers[i], layers[i].self_attn
        records[i] = None
        assert not layer.enable_moe
        x, pli, own = r["x"], r["pli"], r["kv"] is None
        assert own == a.has_kv
        B, L, _ = x.shape
        chunks = [(s, min(s + block, L)) for s in range(0, L, block)]
        params = tree_flatten(layer.trainable_parameters())
        names, vals = [k for k, _ in params], [v for _, v in params]
        acc = [mx.zeros_like(v) for v in vals]

        q, k, v, o = _qkv_o(layer, x, r["kv"], block, window)  # recompute, no gradients yet

        # stage 3: after the attention core, token chunks
        dx, do = [], []
        for s, e in chunks:
            p_s = None if pli is None else pli[:, s:e]
            g, (dxs, dos) = _vjp_params(layer, names, vals, lambda xx, oo: [_stage_out(layer, xx, oo, p_s)],
                                        [x[:, s:e], o[:, s:e]], [dh[:, s:e]])
            acc = [u + w for u, w in zip(acc, g)]
            mx.eval(acc, dxs, dos)
            dx.append(dxs)
            do.append(dos)
        del o
        do = mx.concatenate(do, axis=1).reshape(B, L, a.n_heads, -1).transpose(0, 2, 1, 3)

        # stage 2: attention core, query blocks
        dq, dk, dv = [], mx.zeros_like(k), mx.zeros_like(v)
        for s, e, lo, m in _attn_blocks(layer, L, block, window):
            _, (gq, gk, gv) = mx.vjp(
                lambda qq, kk, vv: [mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=a.scale, mask=m)],
                [q[:, :, s:e], k[:, :, lo:e], v[:, :, lo:e]], [do[:, :, s:e]])
            dk[:, :, lo:e] = dk[:, :, lo:e] + gk
            dv[:, :, lo:e] = dv[:, :, lo:e] + gv
            mx.eval(gq, dk, dv)
            dq.append(gq)
        del do, q, k, v
        dq = mx.concatenate(dq, axis=2)
        if not own:  # keys/values belong to an earlier layer
            j = prev[i]
            dkv[j] = [dkv[j][0] + dk, dkv[j][1] + dv] if j in dkv else [dk, dv]
        elif i in dkv:  # this layer's keys/values were also used by KV-shared layers
            dk, dv = dk + dkv[i][0], dv + dkv[i][1]
            del dkv[i]

        # stage 1: input norm and q/k/v projections, token chunks
        for c, (s, e) in enumerate(chunks):
            cot = [dq[:, :, s:e]] + ([dk[:, :, s:e], dv[:, :, s:e]] if own else [])
            g, (dxs,) = _vjp_params(layer, names, vals, lambda xx: _stage_qkv(layer, xx, s, own),
                                    [x[:, s:e]], cot)
            acc = [u + w for u, w in zip(acc, g)]
            dx[c] = dx[c] + dxs
            mx.eval(acc, dx[c])
        dh = mx.concatenate(dx, axis=1)
        mx.eval(dh, list(dkv.values()))
        flat.update((f"{pre}{i}.{name}", g) for name, g in zip(names, acc))
    assert not dkv and len(flat) == len(full)
    return tree_map_with_path(lambda path, _: flat[path], model.trainable_parameters())


def target_loss_and_grad(model, tokens, start, chunk, grad=True, layerwise=True, block=1024):
    """Mean cross-entropy over targets[start:] and its LoRA gradients, equal to mlx-lm's masked
    default loss (target j, predicting tokens[j + 1], is trained when j >= start = offset - 1).

    MLX is lazy: a summed graph over all chunks keeps every chunk's logits alive at once, so the
    vocabulary head runs eagerly chunk by chunk here, giving the loss and dL/dhidden with one chunk
    of logits in memory. The LoRA gradients then come from a backward pass of the surrogate
    sum(hidden * dL/dhidden), whose gradient equals the true one (chain rule), run layer by layer
    (layerwise_backward; layerwise=False: one autograd pass over the model, the old way).
    Returns (loss, n_targets, grads or None).
    """
    lm = text_model(model)
    inputs, targets = tokens[:, :-1], tokens[:, 1:][:, start:]
    if layerwise:
        h_last, records = recorded_forward(lm, inputs, block, keep=grad)
        hidden = lm.model.norm(h_last)[:, start:, :]
    else:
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
    if layerwise:
        return total / n, n, layerwise_backward(model, records, h_last, start, g_hidden, block)

    def surrogate(m):
        h = text_model(m).model(inputs)[:, start:, :]
        return (h * g_hidden).astype(mx.float32).sum()

    _, grads = nn.value_and_grad(model, surrogate)(model)
    return total / n, n, grads


def load_split(path, tokenizer, max_len, tool_steps_only=True, min_target=9):
    """Examples as (tokens, offset). tool_steps_only keeps only targets that make a tool call: in the
    harness a reply without one ends the task, and after submit_patch nothing more is read. Final
    summaries with empty content render as a bare end-of-turn token (the template drops their
    reasoning), and LoRA v1 learned from them to answer with nothing (Nov 1: 4-5 of 30 held-out
    steps empty vs 0 for base; Kaggle panel24 0/24). Targets under min_target tokens are dropped too.
    Returns (examples, skipped as {reason: count})."""
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    # Rows from tools/build_rft.py carry the token ids as served ("prompt_ids", "completion_ids");
    # chat rows ({"messages", "tools"}, tools/sft_to_mlx.py) are rendered here.
    served = bool(rows) and "prompt_ids" in rows[0]
    ds = None if served else ChatDataset(rows, tokenizer, mask_prompt=True)
    out, skipped = [], {"too long": 0, "no tool call": 0, "short target": 0}
    for i in range(len(rows)):
        is_tool = rows[i]["kind"].startswith("tool:") if served else bool(rows[i]["messages"][-1].get("tool_calls"))
        if tool_steps_only and not is_tool:
            skipped["no tool call"] += 1
            continue
        if served:
            tokens, offset = rows[i]["prompt_ids"] + rows[i]["completion_ids"], len(rows[i]["prompt_ids"])
            min_target = 1  # the short final answer after submit_patch is the step that ends a session
        else:
            tokens, offset = ds.process(rows[i])
        if len(tokens) > max_len:
            skipped["too long"] += 1
            continue
        if len(tokens) - offset < min_target:
            skipped["short target"] += 1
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
    first = open(os.path.join(cfg["data"], "train.jsonl")).readline() if os.path.exists(os.path.join(cfg["data"], "train.jsonl")) else ""
    served_rows = '"prompt_ids"' in first  # already rendered and tokenised as served: the template is not used
    if not served_rows and os.path.exists(tpl) and "enable_thinking | default(true)" not in open(tpl).read():
        raise SystemExit(f"{tpl} defaults to thinking off. Run tools/sft_to_mlx.py ... --patch-template "
                         "(or rebuild the data with it) before training.")
    model, tokenizer = load(cfg["model"])
    model.freeze()
    n_layers = len(model.layers) if cfg["num_layers"] == -1 else cfg["num_layers"]
    cfg["num_layers"] = n_layers
    linear_to_lora_layers(model, n_layers, cfg["lora_parameters"])
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"LoRA parameters: {n_train / 1e6:.2f} M over {n_layers} layers", flush=True)
    # (no grad_checkpoint: layerwise_backward recomputes each layer itself)
    if args.attn_block:
        print(f"layer-by-layer forward/backward: {args.attn_block}-token chunks and query blocks, "
              f"sliding window {text_model(model).args.sliding_window}", flush=True)

    max_len = cfg["max_seq_length"]
    only = cfg.get("tool_steps_only", True)
    train, skip_t = load_split(os.path.join(cfg["data"], "train.jsonl"), tokenizer, max_len, only)
    valid, skip_v = load_split(os.path.join(cfg["data"], "valid.jsonl"), tokenizer, max_len, only)
    print(f"train {len(train)} (skipped {skip_t}, max {max_len} tokens), valid {len(valid)} (skipped {skip_v})",
          flush=True)
    if not train:
        raise SystemExit(f"no training example fits {max_len} tokens; raise --max-seq-length")

    # Optional gentle-training knobs (on-policy runs): `epochs` sets iters to that many passes,
    # `grad_accumulation` averages the gradients of N examples per optimizer update, `warmup_fraction`
    # ramps the learning rate linearly over the first updates.
    if cfg.get("epochs"):
        cfg["iters"] = int(len(train) * cfg["epochs"])
    accum = int(cfg.get("grad_accumulation", 1))
    n_updates = max(1, cfg["iters"] // accum)
    warm = int(n_updates * cfg.get("warmup_fraction", 0.0))
    opt = optim.Adam(learning_rate=cfg["learning_rate"])
    print(f"{cfg['iters']} examples, {n_updates} updates (accumulation {accum}, warmup {warm}), "
          f"lr {cfg['learning_rate']}, LoRA scale {cfg['lora_parameters'].get('scale')}", flush=True)
    chunk = args.chunk
    acc, updates = None, 0

    def evaluate():
        model.eval()
        n = len(valid) if cfg["val_batches"] == -1 else min(len(valid), cfg["val_batches"])
        tot = toks = 0.0
        for tokens, offset in valid[:n]:
            l, k, _ = target_loss_and_grad(model, mx.array([tokens]), offset - 1, chunk, grad=False,
                                           block=args.attn_block or len(tokens))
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
                if it > 1:  # iteration 1 is the untrained adapter: never export that as "best"
                    save(model, cfg, os.path.join(adapter_path, "best"))
        if pos >= len(order):
            random.shuffle(order)
            pos = 0
        tokens, offset = train[order[pos]]
        pos += 1
        l, k, grads = target_loss_and_grad(model, mx.array([tokens]), offset - 1, chunk,
                                           block=args.attn_block or len(tokens))
        if accum == 1:
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        else:
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
            mx.eval(acc)
            if it % accum == 0 or it == cfg["iters"]:
                n_acc = accum if it % accum == 0 else it % accum
                updates += 1
                if warm:
                    opt.learning_rate = cfg["learning_rate"] * min(1.0, updates / warm)
                opt.update(model, tree_map(lambda g: g / n_acc, acc))
                mx.eval(model.parameters(), opt.state)
                acc = None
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
