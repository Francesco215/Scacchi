"""Cooperative BF16 forward and backward megakernels for the flat Go 9x9 trunk."""

from functools import lru_cache

import jax
import jax.numpy as jnp

from ._library import compute_capability, load_library


@lru_cache(maxsize=1)
def _register():
    if jax.default_backend() != "gpu" or compute_capability() != "120a":
        raise RuntimeError("The cooperative Go9 training trunk is built for SM 12.0a")
    lib = load_library()
    for symbol in ("ScacchiPersistentTrunkForward", "ScacchiPersistentTrunkBackward"):
        jax.ffi.register_ffi_target(symbol, jax.ffi.pycapsule(getattr(lib, symbol)), platform="CUDA", api_version=1)


def _call(x, weights, affine, qk_affine, trig):
    batch, positions, channels = x.shape
    layers = weights.shape[0]
    if not (positions == 81 and channels == 192 and 1 <= layers <= 4):
        raise ValueError("persistent trunk requires 1..4 flat blocks and 9x9 inputs with 192 channels")
    if x.dtype != jnp.bfloat16 or weights.dtype != jnp.bfloat16:
        raise ValueError("persistent trunk requires BF16 activations and packed weights")
    _register()
    tape_width = 11 * channels + 3 * 512
    output_shapes = (
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        jax.ShapeDtypeStruct((layers, batch, positions, tape_width), x.dtype),
        jax.ShapeDtypeStruct((layers, batch, positions, 6, positions), jnp.float32),
    )
    return jax.ffi.ffi_call("ScacchiPersistentTrunkForward", output_shapes)(x, weights, affine, qk_affine, trig)


@jax.custom_vjp
def persistent_trunk(x, weights, affine, qk_affine, trig):
    """Run all residual, attention and SwiGLU trunk layers in one cooperative launch.

    Each weight row concatenates flattened QKV, output, gate/up and down
    matrices in JAX input-by-output order. The affine rows hold attention and
    FFN scale and bias. Q/K affine holds the two head-normalization transforms.
    Trigonometry is BF16 [layers, 81, 6, 16, 2], with cosine then sine.
    """
    y, _, _ = _call(x, weights, affine, qk_affine, trig)
    return y


def _forward(*args):
    output, tape, probs = _call(*args)
    return output, (*args, tape, probs)


def _backward(saved, grad):
    x = saved[0]
    batch, positions, channels = x.shape
    scratch_width = 11 * channels + 3 * 512 + 6 * positions
    outputs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in saved[:5]) + (
        jax.ShapeDtypeStruct((batch, positions, scratch_width), x.dtype),
        jax.ShapeDtypeStruct((batch, positions, 6, 2), jnp.float32),
    )
    gradients = jax.ffi.ffi_call("ScacchiPersistentTrunkBackward", outputs)(*saved, grad)
    return tuple(gradients[:5])


persistent_trunk.defvjp(_forward, _backward)
