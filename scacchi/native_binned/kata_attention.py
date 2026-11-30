"""Fused BF16/FP16 self-attention for short board sequences on CUDA."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt


def _short_attention(q, k, v, grad=None):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("expected equal [batch, sequence, heads, channels] Q, K and V")
    batch, sequence, heads, channels = q.shape
    if not (1 <= sequence <= 128 and channels == 32):
        raise ValueError("short board attention requires 1..128 positions and head dimension 32")
    if q.dtype not in (jnp.float16, jnp.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("short board attention requires matching BF16 or FP16 operands")

    # One thread block owns every position in one head of one board. Scores
    # and their gradients fit on chip even for a partial tile.
    tile_rows = max(16, pl.next_power_of_2(sequence))
    scale = 1 / math.sqrt(channels)
    backward = grad is not None

    def kernel(*refs):
        positions = jnp.arange(tile_rows)
        valid_row = positions[:, None] < sequence
        tile = pl.dslice(0, tile_rows)

        def load(ref):
            return plt.load(ref.at[tile, :], mask=valid_row, other=0.0)

        def store(ref, values):
            plt.store(ref.at[tile, :], values.astype(ref.dtype), mask=valid_row)

        query, key, value = (load(ref) for ref in refs[:3])
        scores = pl.dot(query, key.T) * scale
        scores = jnp.where(positions[None, :] < sequence, scores, -jnp.inf)
        probs = jax.nn.softmax(scores, axis=-1)
        if backward:
            # Reconstruct probabilities instead of storing an S x S activation.
            dout = load(refs[3])
            dprobs = pl.dot(dout, value.T)
            dscores = probs * (dprobs - jnp.sum(probs * dprobs, axis=1, keepdims=True))
            dscores = (dscores * scale).astype(query.dtype)
            store(refs[4], pl.dot(dscores, key))
            store(refs[5], pl.dot(dscores.T, query))
            store(refs[6], pl.dot(probs.astype(dout.dtype).T, dout))
        else:
            store(refs[3], pl.dot(probs.astype(value.dtype), value))

    spec = pl.BlockSpec((None, sequence, None, channels), lambda b, h: (b, 0, h, 0))
    operands = (q, k, v, grad) if backward else (q, k, v)
    return pl.pallas_call(
        kernel,
        grid=(batch, heads),
        in_specs=(spec,) * len(operands),
        out_specs=(spec, spec, spec) if backward else spec,
        out_shape=(q, k, v) if backward else q,
        compiler_params=plt.CompilerParams(num_warps=4, num_stages=1),
        name="kata_short_attention_bwd" if backward else "kata_short_attention_fwd",
    )(*operands)


@jax.custom_vjp
def training_attention(q, k, v):
    """Compute noncausal self-attention for [B, S<=128, H, 32] board tensors."""
    return _short_attention(q, k, v)


def _forward(q, k, v):
    return _short_attention(q, k, v), (q, k, v)


def _backward(saved, dout):
    return _short_attention(*saved, grad=dout)


training_attention.defvjp(_forward, _backward)
