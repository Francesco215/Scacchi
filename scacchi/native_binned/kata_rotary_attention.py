"""Fused KataGo Q/K RMSNorm, learned 2D rotary embedding and board attention."""

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt


def _trigonometry(frequencies, height, width):
    positions = jnp.arange(height * width)
    x = (positions % width).astype(jnp.float32) - (width - 1) / 2
    y = (positions // width).astype(jnp.float32) - (height - 1) / 2
    angle = x[:, None, None] * frequencies[None, :, :, 0] + y[:, None, None] * frequencies[None, :, :, 1]
    return jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)


def _rotary_attention(qkv, affine, trig, height, width, eps, grad=None):
    batch, sequence, projections, heads, dim = qkv.shape
    if not (1 <= sequence <= 128 and sequence == height * width and projections == 3 and dim == 32):
        raise ValueError("expected 1..128 board positions and packed [B, H*W, 3, heads, 32] QKV")
    if qkv.dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError("expected BF16 or FP16 QKV")
    if affine.shape != (4, dim) or trig.shape != (sequence, heads, dim // 2, 2):
        raise ValueError("Q/K affine and rotary embedding dimensions must match QKV")
    if affine.dtype != jnp.float32 or trig.dtype != jnp.float32:
        raise ValueError("expected FP32 Q/K affine parameters and rotary embeddings")
    rows = max(16, pl.next_power_of_2(sequence))
    backward = grad is not None

    def kernel(packed, affine_ref, trig_ref, *other):
        tile = pl.dslice(0, rows)
        positions = jnp.arange(rows)
        mask = (positions < sequence)[:, None]

        def load(ref):
            return plt.load(ref, mask=mask, other=0.0)

        def store(ref, values):
            plt.store(ref, values.astype(ref.dtype), mask=mask)

        cos32 = load(trig_ref.at[tile, :, 0])
        sin32 = load(trig_ref.at[tile, :, 1])
        cos = cos32.astype(packed.dtype)
        sin = sin32.astype(packed.dtype)

        def prepare(index):
            raw = load(packed.at[tile, index, :]).astype(jnp.float32)
            inv_rms = jax.lax.rsqrt(jnp.mean(raw * raw, axis=1, keepdims=True) + eps)
            norm = raw * inv_rms
            scale = affine_ref[2 * index, :]
            bias = affine_ref[2 * index + 1, :]
            z = (norm * scale + bias).astype(packed.dtype)
            za, zb = jnp.split(z, 2, axis=-1)
            rotated_a = za * cos - zb * sin
            rotated_b = za * sin + zb * cos
            # Interleaving the two halves applies the same coordinate permutation
            # to Q and K, leaving every attention score unchanged.
            rotated = jnp.stack((rotated_a, rotated_b), axis=-1).reshape((rows, dim))
            return rotated, (inv_rms, norm, scale, za, zb)

        query, query_residuals = prepare(0)
        key, key_residuals = prepare(1)
        value = load(packed.at[tile, 2, :])
        scale = 1 / math.sqrt(dim)
        scores = pl.dot(query, key.T) * scale
        probs = jax.nn.softmax(jnp.where(positions[None, :] < sequence, scores, -jnp.inf), axis=1)
        if not backward:
            store(other[0].at[tile, :], pl.dot(probs.astype(value.dtype), value))
            return

        grad_ref, dqkv, daffine, dfreq = other
        dout = load(grad_ref.at[tile, :])
        dprobs = pl.dot(dout, value.T)
        dscores = probs * (dprobs - jnp.sum(probs * dprobs, axis=1, keepdims=True))
        dscores = (dscores * scale).astype(value.dtype)
        store(dqkv.at[tile, 2, :], pl.dot(probs.astype(value.dtype).T, dout))

        def prepare_backward(index, drotated, saved):
            inv_rms, norm, scales, za, zb = saved
            dy0, dy1 = jnp.unstack(drotated.astype(value.dtype).reshape((rows, dim // 2, 2)), axis=-1)
            dza = dy0 * cos + dy1 * sin
            dzb = dy1 * cos - dy0 * sin
            dcos = dy0 * za + dy1 * zb
            dsin = dy1 * za - dy0 * zb
            dz = jnp.stack((dza, dzb), axis=-1).swapaxes(1, 2).reshape((rows, dim)).astype(jnp.float32)
            dnorm = dz * scales
            dx = inv_rms * (dnorm - norm * jnp.mean(dnorm * norm, axis=1, keepdims=True))
            store(dqkv.at[tile, index, :], dx)
            daffine[2 * index, :] = jnp.sum(jnp.where(mask, dz * norm, 0.0), axis=0)
            daffine[2 * index + 1, :] = jnp.sum(jnp.where(mask, dz, 0.0), axis=0)
            return dsin.astype(jnp.float32) * cos32 - dcos.astype(jnp.float32) * sin32

        dtheta = prepare_backward(0, pl.dot(dscores, key), query_residuals)
        dtheta += prepare_backward(1, pl.dot(dscores.T, query), key_residuals)
        dtheta = jnp.where(mask, dtheta, 0.0)
        x = (positions % width).astype(jnp.float32) - (width - 1) / 2
        y = (positions // width).astype(jnp.float32) - (height - 1) / 2
        dfreq[:, 0] = jnp.sum(dtheta * x[:, None], axis=0)
        dfreq[:, 1] = jnp.sum(dtheta * y[:, None], axis=0)

    packed = pl.BlockSpec((None, sequence, 3, None, dim), lambda b, h: (b, 0, 0, h, 0))
    attention = pl.BlockSpec((None, sequence, None, dim), lambda b, h: (b, 0, h, 0))
    trig_spec = pl.BlockSpec((sequence, None, dim // 2, 2), lambda b, h: (0, h, 0, 0))
    affine_spec = pl.BlockSpec((4, dim), lambda b, h: (0, 0))
    specs = (packed, affine_spec, trig_spec)
    args = (qkv, affine, trig)
    if backward:
        specs += (attention,)
        args += (grad,)
        out_specs = (
            packed,
            pl.BlockSpec((None, None, 4, dim), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((None, None, dim // 2, 2), lambda b, h: (b, h, 0, 0)),
        )
        out_shapes = (
            qkv,
            jax.ShapeDtypeStruct((batch, heads, 4, dim), jnp.float32),
            jax.ShapeDtypeStruct((batch, heads, dim // 2, 2), jnp.float32),
        )
    else:
        out_specs = attention
        out_shapes = jax.ShapeDtypeStruct((batch, sequence, heads, dim), qkv.dtype)
    # The full Go9 backward tile uses over half an SM's shared memory, so
    # only one CTA fits. Eight warps supply more independent work per CTA.
    num_warps = 8 if backward and sequence == 81 and heads == 6 else 4
    result = pl.pallas_call(
        kernel,
        grid=(batch, heads),
        in_specs=specs,
        out_specs=out_specs,
        out_shape=out_shapes,
        compiler_params=plt.CompilerParams(num_warps=num_warps, num_stages=1),
        name="kata_qk_rope_attn_bwd" if backward else "kata_qk_rope_attn_fwd",
    )(*args)
    if backward:
        # Each CTA emits one partial per shared parameter. Reduce in FP32 and
        # fixed array order so concurrent boards never race on weight gradients.
        dqkv, daffine, dfreq = result
        return dqkv, daffine.sum(axis=(0, 1)), dfreq.sum(axis=0)
    return result


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def rotary_attention(qkv, affine, frequencies, height, width, eps=1e-5):
    """Apply affine Q/K RMSNorm, learned 2D RoPE and self-attention.

    QKV has shape [B, height*width, 3, heads, 32]. The four FP32 affine
    rows hold Q scale, Q bias, K scale, K bias. Frequencies have shape
    [heads, 16, 2]. The board coordinate convention matches KataRoPEAttention.
    """
    return _rotary_attention(qkv, affine, _trigonometry(frequencies, height, width), height, width, eps)


def _forward(qkv, affine, frequencies, height, width, eps):
    trig = _trigonometry(frequencies, height, width)
    return _rotary_attention(qkv, affine, trig, height, width, eps), (qkv, affine, trig)


def _backward(height, width, eps, saved, grad):
    return _rotary_attention(*saved, height, width, eps, grad)


rotary_attention.defvjp(_forward, _backward)
