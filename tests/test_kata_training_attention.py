import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi.native_binned.kata_attention import training_attention


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA Pallas kernel")
@pytest.mark.parametrize("sequence", [9, 64, 81, 121])
def test_short_board_attention_matches_float32_forward_and_vjp(sequence):
    shape = (3, sequence, 6, 32)
    q, k, v, dout = (
        jax.random.normal(jax.random.key(seed), shape, dtype=jnp.bfloat16)
        for seed in range(4)
    )

    def forward_and_grad(fn, q, k, v, dout):
        result, pullback = jax.vjp(fn, q, k, v)
        return (result, *pullback(dout))

    actual = jax.jit(lambda *args: forward_and_grad(training_attention, *args))(q, k, v, dout)
    reference = forward_and_grad(
        jax.nn.dot_product_attention, *(x.astype(jnp.float32) for x in (q, k, v, dout))
    )
    for computed, expected in zip(actual, reference, strict=True):
        assert computed.shape == shape
        assert computed.dtype == jnp.bfloat16
        difference = np.asarray(computed, dtype=np.float32) - np.asarray(expected)
        assert np.linalg.norm(difference) < 0.006 * np.linalg.norm(expected)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA Pallas kernel")
@pytest.mark.parametrize("height,width,heads", [(5, 7, 3), (9, 9, 6)])
def test_rotary_attention_returns_all_parameter_gradients(height, width, heads):
    from scacchi.native_binned.kata_rotary_attention import rotary_attention

    seq = height * width
    qkv = jax.random.normal(jax.random.key(0), (3, seq, 3, heads, 32), dtype=jnp.bfloat16)
    dout = jax.random.normal(jax.random.key(1), (3, seq, heads, 32), dtype=qkv.dtype)
    affine = jax.random.normal(jax.random.key(2), (4, 32)) * 0.25 + jnp.array([1, 0, 1, 0])[:, None]
    freq = jax.random.normal(jax.random.key(3), (heads, 16, 2))

    def reference(qkv, affine, freq):
        pos = jnp.arange(seq)
        x = (pos % width) - (width - 1) / 2
        y = (pos // width) - (height - 1) / 2
        angle = x[:, None, None] * freq[..., 0] + y[:, None, None] * freq[..., 1]
        cos, sin = jnp.cos(angle).astype(qkv.dtype), jnp.sin(angle).astype(qkv.dtype)

        def norm_rope(t, scale, bias):
            xf = t.astype(jnp.float32)
            z = (xf * jax.lax.rsqrt(jnp.mean(xf ** 2, axis=-1, keepdims=True) + 1e-5) * scale + bias)
            a, b = jnp.split(z.astype(t.dtype), 2, axis=-1)
            return jnp.concatenate((a*cos - b*sin, a*sin + b*cos), axis=-1)

        q = norm_rope(qkv[:, :, 0], affine[0], affine[1])
        k = norm_rope(qkv[:, :, 1], affine[2], affine[3])
        return training_attention(q, k, qkv[:, :, 2])

    def run(fn):
        output, backward = jax.vjp(fn, qkv, affine, freq)
        return output, *backward(dout)

    expected = run(reference)
    got = run(lambda q, a, f: rotary_attention(q, a, f, height, width))
    for actual, ref, tolerance in zip(got, expected, (0.003, 0.004, 0.004, 0.013), strict=True):
        actual, ref = np.asarray(actual, dtype=np.float32), np.asarray(ref, dtype=np.float32)
        assert actual.shape == ref.shape
        assert np.linalg.norm(actual - ref) < tolerance * np.linalg.norm(ref)
