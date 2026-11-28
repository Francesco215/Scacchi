"""Fuse the BF16 SwiGLU activation with its signed INT8 down-projection pack."""
from functools import lru_cache

import jax
import jax.numpy as jnp

from ._library import load_library, register_kata_train_int8
from .kata_tf_train_linear import _int8_backward, _int8_forward_packed


@lru_cache(maxsize=1)
def _target():
    register_kata_train_int8()
    name = "scacchi_kata_train_int8_swiglu"
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(load_library().ScacchiKataTrainInt8SwiGLU),
                                platform="CUDA", api_version=1)
    return name


def pack_swiglu(gu):
    rows, width = gu.shape
    layout = (jax.ShapeDtypeStruct((rows, width // 2), jnp.int8),
              jax.ShapeDtypeStruct((rows,), jnp.float32))
    return jax.ffi.ffi_call(_target(), layout)(gu)


def _activation(gu):
    g, u = jnp.split(gu, 2, axis=-1)
    return jax.nn.silu(g) * u


def _forward(gu, weight, key):
    q, scale = pack_swiglu(gu)
    out, linear = _int8_forward_packed(q, scale, gu.dtype, weight, key)
    return out, (gu, linear)


@jax.custom_vjp
def _down(gu, weight, key):
    return _forward(gu, weight, key)[0]


def _backward(saved, grad):
    gu, linear = saved
    dh, dw, _ = _int8_backward(linear, grad)
    _, activation_vjp = jax.vjp(_activation, gu)
    return activation_vjp(dh)[0], dw, None


_down.defvjp(_forward, _backward)


def swiglu_down(gu, weight, key):
    result = _down(gu.reshape(-1, gu.shape[-1]), weight, key)
    return result.reshape(*gu.shape[:-1], weight.shape[-1])
