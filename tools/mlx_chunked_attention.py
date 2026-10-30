"""Blockwise attention for Gemma 4 LoRA training in MLX (used by tools/mlx_train_lora.py).

mx.fast.scaled_dot_product_attention is fused in the forward pass, but its gradient builds the
full (heads x L x L) score matrices: the Mac probe peaked at 138-149 GB for 15.5-16.2k-token
examples, growing with the square of the length. This splits the queries into blocks of
`block` rows, each run as its own checkpointed fused attention over only the keys it can see:
all earlier keys for full-attention layers, and just the last `window` keys for sliding-window
layers (5 of every 6 E4B layers, window 512). Peak attention memory then grows with
block x L on full layers and block x (block + window) on sliding ones.

Training only: with a KV cache (generation) or short inputs the original function runs.

Since Oct 30 tools/mlx_train_lora.py runs attention blockwise itself (layer by layer, with
_block_mask from here) and no longer patches gemma4_text; enable() is kept for the CPU tests.
"""
import mlx.core as mx
from mlx_lm.models import gemma4_text

_original = gemma4_text.scaled_dot_product_attention


def _block_mask(s, e, lo, window):
    rows = mx.arange(s, e)[:, None]
    cols = mx.arange(lo, e)[None]
    m = rows >= cols
    if window is not None:
        m = m & (rows < cols + window)
    return m


def make_blockwise(block, window):
    def attention(queries, keys, values, cache, scale, mask, sinks=None):
        L = queries.shape[2]
        if cache is not None or sinks is not None or L <= block or keys.shape[2] != L:
            return _original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        # gemma4_text passes "causal" for full-attention layers and a boolean array (from
        # create_causal_mask with window_size) for sliding layers once L exceeds the window.
        win = window if isinstance(mask, mx.array) else None
        outs = []
        for s in range(0, L, block):
            e = min(s + block, L)
            lo = 0 if win is None else max(0, s - win + 1)
            m = _block_mask(s, e, lo, win)
            fn = mx.checkpoint(lambda q, k, v, m=m: mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=m))
            outs.append(fn(queries[:, :, s:e], keys[:, :, lo:e], values[:, :, lo:e]))
        return mx.concatenate(outs, axis=2)

    return attention


def enable(model, block=1024):
    """Patch gemma4_text attention for training; returns the window size used."""
    lm = getattr(model, "language_model", model)
    window = lm.args.sliding_window
    gemma4_text.scaled_dot_product_attention = make_blockwise(block, window)
    return window


def disable():
    gemma4_text.scaled_dot_product_attention = _original
