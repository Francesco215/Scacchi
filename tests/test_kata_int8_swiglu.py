import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi.native_binned.kata_int8_swiglu import pack_swiglu, swiglu_down
from scacchi.native_binned.kata_tf_train_linear import _int8_pack, training_linear


pytestmark = pytest.mark.skipif(
    getattr(jax.devices()[0], "compute_capability", None) != "12.0",
    reason="signed INT8 SwiGLU requires SM120",
)


def _activation(gu):
    gate, up = jnp.split(gu, 2, axis=-1)
    return jax.nn.silu(gate) * up


def test_packed_swiglu_matches_unfused_bytes_and_scales():
    # Exercise every finite BF16 gate bit pattern at several up magnitudes.
    gate = jnp.arange(65536, dtype=jnp.uint16).view(jnp.bfloat16).reshape(-1, 512)
    gate = jnp.where(jnp.isfinite(gate), gate, 0)
    up = jnp.resize(jnp.array([-1, .5, .75, 1], jnp.bfloat16), gate.shape)
    gu = jnp.concatenate([gate, up], axis=-1)
    gu = jnp.concatenate([gu, jnp.zeros((1, 1024), jnp.bfloat16)])
    reference = jax.jit(lambda x: _int8_pack(_activation(x), jnp.ones((1,), jnp.float32), jnp.uint32(0), 0))
    for actual, expected in zip(jax.jit(pack_swiglu)(gu), reference(gu), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_swiglu_down_matches_trainable_projection_and_vjp():
    gu = jax.random.normal(jax.random.key(10), (7, 81, 1024), dtype=jnp.bfloat16)
    weight = jax.random.normal(jax.random.key(11), (512, 192), dtype=jnp.float32) / 23
    dy = jax.random.normal(jax.random.key(12), (7, 81, 192), dtype=jnp.bfloat16)
    key = jax.random.key(13)

    def evaluate(fn):
        def value_and_grad(gu, weight, dy):
            value, pullback = jax.vjp(fn, gu, weight)
            return value, *pullback(dy)

        return jax.jit(value_and_grad)(gu, weight, dy)

    actual = evaluate(lambda x, w: swiglu_down(x, w, key))
    expected = evaluate(lambda x, w: training_linear(_activation(x), w, key, "int8"))
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)
