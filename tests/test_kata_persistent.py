import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi.native_binned.kata_attention import training_attention
from scacchi.native_binned.kata_persistent import persistent_trunk


def _reference(x, weights, affine, qk_affine, trig):
    batch, seq, channels = x.shape
    heads, dim, ffn = 6, 32, 512

    def norm(values, scale, bias):
        fp = values.astype(jnp.float32)
        return (fp * jax.lax.rsqrt(jnp.mean(fp**2, axis=-1, keepdims=True) + 1e-5) * scale + bias).astype(x.dtype)

    def rotate(values, cosine, sine):
        a, b = jnp.split(values, 2, axis=-1)
        return jnp.concatenate((a * cosine - b * sine, a * sine + b * cosine), axis=-1)

    for layer in range(weights.shape[0]):
        boundaries = (3 * channels**2, 4 * channels**2, 4 * channels**2 + channels * 2 * ffn)
        w_qkv, w_out, w_gu, w_down = jnp.split(weights[layer], boundaries)
        x_norm = norm(x, *affine[layer, :2])
        packed = (x_norm @ w_qkv.reshape(channels, 3 * channels)).reshape(batch, seq, 3, heads, dim)
        cos, sin = trig[layer, ..., 0], trig[layer, ..., 1]
        q = rotate(norm(packed[:, :, 0], *qk_affine[layer, :2]), cos, sin)
        k = rotate(norm(packed[:, :, 1], *qk_affine[layer, 2:]), cos, sin)
        attended = training_attention(q, k, packed[:, :, 2])
        x = x + attended.reshape(batch, seq, channels) @ w_out.reshape(channels, channels)
        x_norm = norm(x, *affine[layer, 2:])
        gate, up = jnp.split(x_norm @ w_gu.reshape(channels, 2 * ffn), 2, -1)
        x = x + (jax.nn.silu(gate) * up) @ w_down.reshape(ffn, channels)
    return x


def _sm120():
    return jax.default_backend() == "gpu" and str(jax.devices()[0].compute_capability) == "12.0"


@pytest.mark.skipif(not _sm120(), reason="cooperative SM120 training kernel")
def test_persistent_trunk_forward_and_every_gradient_group():
    # Three boards leave a partial WMMA row tile. Two layers also exercise
    # layer offsets and propagation through both residual branches.
    batch, layers = 3, 2
    normal = jax.random.normal
    key = jax.random.key
    x = normal(key(0), (batch, 81, 192), dtype=jnp.bfloat16)
    weights = normal(key(1), (layers, 442368), dtype=x.dtype) * 0.035
    base = jnp.array([1, 0, 1, 0])[None, :, None]
    affine = base + 0.05 * normal(key(2), (layers, 4, 192))
    qk_affine = base + 0.2 * normal(key(3), (layers, 4, 32))
    angle = normal(key(4), (layers, 81, 6, 16))
    trig = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1).astype(x.dtype)
    dout = normal(key(5), x.shape, dtype=x.dtype)
    inputs = (x, weights, affine, qk_affine, trig)

    def value_and_all_grads(fn):
        def apply(*args):
            output, backward = jax.vjp(fn, *args)
            return output, *backward(dout)
        return jax.jit(apply)(*inputs)

    got = value_and_all_grads(persistent_trunk)
    expected = value_and_all_grads(_reference)
    for actual, ref, tolerance in zip(got, expected, (0.008, 0.012, 0.018, 0.018, 0.025, 0.025), strict=True):
        actual, ref = np.asarray(actual, dtype=np.float32), np.asarray(ref, dtype=np.float32)
        assert actual.shape == ref.shape
        assert np.linalg.norm(actual - ref) < tolerance * np.linalg.norm(ref)
