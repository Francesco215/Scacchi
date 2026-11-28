"""SM120 signed INT8 and block-scaled training projections for the KataTransformer."""
from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._library import load_library, register_kata_train_int8, register_kata_train_quant_grad


class _Operand(NamedTuple):
    values: jax.Array
    scales: jax.Array


@lru_cache(maxsize=1)
def _pack_target():
    # Both training targets live in the same SM120-only CUDA translation unit.
    register_kata_train_quant_grad()
    name = "scacchi_kata_train_pack"
    handler = jax.ffi.pycapsule(load_library().ScacchiKataTrainPack)
    jax.ffi.register_ffi_target(name, handler, platform="CUDA", api_version=1)
    return name


def _chunk_size(tokens):
    # Cap the dW split-K reduction at 1024 and minimize padding on odd boards.
    groups = (tokens + 1023) // 1024
    return (tokens + 32 * groups - 1) // (32 * groups) * 32


def _layouts(rows, cols, chunk, nvfp4=False):
    groups = (rows + chunk - 1) // chunk
    shapes = (
        (rows, cols // (2 if nvfp4 else 1)),
        (rows, cols // (16 if nvfp4 else 32)),
        (groups, cols, chunk),
        (groups, cols, chunk // 32),
    )
    return tuple(jax.ShapeDtypeStruct(shape, jnp.uint8) for shape in shapes)


def _operands(buffers, nvfp4):
    row_q, row_s, col_q, col_s = buffers
    if nvfp4:
        data = jax.lax.bitcast_convert_type(row_q, jnp.float4_e2m1fn)
        row = _Operand(data.reshape(row_q.shape[0], -1), row_s.view(jnp.float8_e4m3fn))
    else:
        row = _Operand(row_q.view(jnp.float8_e4m3fn), row_s.view(jnp.float8_e8m0fnu))
    transposed = _Operand(col_q.view(jnp.float8_e4m3fn), col_s.view(jnp.float8_e8m0fnu))
    return row, transposed


def _pack(x, key, mode, *, activation):
    rows, cols = x.shape
    chunk = _chunk_size(rows) if activation else rows
    nvfp4 = mode == "nvfp4"
    if nvfp4:
        magnitude = jnp.abs(x.astype(jnp.float32))
        peak = jnp.max(magnitude, axis=-1, keepdims=True) if activation else jnp.max(magnitude)
        # Reserve headroom for both Four Over Six candidates on activations.
        outer = peak * (1.0 / (448 * (4 if activation else 6)))
        outer = jnp.where(peak > 0, jnp.maximum(outer, jnp.finfo(jnp.float32).tiny), 1)
    else:
        outer = jnp.float32(1)
    fn = jax.ffi.ffi_call(_pack_target(), _layouts(rows, cols, chunk, nvfp4))
    fmt = 2 if nvfp4 and activation else int(nvfp4)
    row, transposed = _operands(fn(x, outer, key, format=np.int64(fmt)), nvfp4)
    return row, transposed, outer


def _gemm(lhs, rhs, dtype):
    # cuDNN blockScaledDot accumulates in FP32. A leading batch axis is
    # required, including for ordinary (non split-K) matrix products.
    batched = lhs.values.ndim == 3

    def batch(t):
        return t if batched else t[None]

    out = jax.nn.scaled_matmul(
        batch(lhs.values), batch(rhs.values), batch(lhs.scales), batch(rhs.scales),
        preferred_element_type=dtype,
    )
    return out if batched else out[0]


def _forward(x, weight, key, mode):
    # Independent streams for the two transposed forward operands and the
    # two orientations of the cotangent used in the two backward GEMMs.
    seeds = jax.random.bits(key, (4,), jnp.uint32)
    lhs, x_trans, x_outer = _pack(x, seeds[0], mode, activation=True)
    rhs, w_trans, w_outer = _pack(weight.T, seeds[1], mode, activation=False)
    if mode == "nvfp4":
        out = (_gemm(lhs, rhs, x.dtype).astype(jnp.float32) * (x_outer * w_outer)).astype(x.dtype)
    else:
        out = _gemm(lhs, rhs, x.dtype)
    return out, (x_trans, w_trans, seeds[2:], jnp.zeros((), x.dtype), jnp.zeros((), weight.dtype))


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _linear(x, weight, key, mode):
    return _forward(x, weight, key, mode)[0]


def _backward(mode, saved, grad):
    x_trans, w_trans, seeds, x_token, weight_token = saved
    rows, cols = grad.shape
    fn = jax.ffi.ffi_call(register_kata_train_quant_grad(), _layouts(rows, cols, _chunk_size(rows)))
    dy, dy_trans = _operands(fn(grad, seeds), False)
    rhs = _Operand(w_trans.values[0], w_trans.scales[0])
    dx = _gemm(dy, rhs, x_token.dtype)
    partials = _gemm(x_trans, dy_trans, jnp.float32)
    dw = jnp.sum(partials, axis=0).astype(weight_token.dtype)
    return dx, dw, None


_linear.defvjp(_forward, _backward)


def _int8_pack(x, scale, seed, direction):
    rows, cols = x.shape
    chunk = _chunk_size(rows)
    groups = (rows + chunk - 1) // chunk
    padded_rows = groups * chunk if direction == 2 else rows
    scales = groups * cols if direction == 2 else rows
    layout = (jax.ShapeDtypeStruct((padded_rows, cols), jnp.int8), jax.ShapeDtypeStruct((scales,), jnp.float32))
    pack, _, _ = register_kata_train_int8()
    return jax.ffi.ffi_call(pack, layout)(x, scale, seed, direction=np.int64(direction))


def _int8_product(a, b, a_scale, b_scale, dtype):
    if dtype == jnp.bfloat16 and a.shape[1] % 64 == 0 and b.shape[0] % 64 == 0:
        _, gemm, _ = register_kata_train_int8()
        shape = jax.ShapeDtypeStruct((a.shape[0], b.shape[0]), dtype)
        return jax.ffi.ffi_call(gemm, shape)(a, b, a_scale, b_scale)
    accum = jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
    return (accum.astype(jnp.float32) * a_scale[:, None] * b_scale[None, :]).astype(dtype)


def _int8_forward(x, weight, key):
    one = jnp.ones((1,), jnp.float32)
    seed = jnp.uint32(0)
    xq, xs = _int8_pack(x, one, seed, 0)
    return _int8_forward_packed(xq, xs, x.dtype, weight, key)


def _int8_forward_packed(xq, xs, x_dtype, weight, key):
    wq, ws = _int8_pack(weight.T, jnp.ones((1,), jnp.float32), jnp.uint32(0), 0)
    y = _int8_product(xq, wq, xs, ws, x_dtype)
    return y, (xq, xs, wq, ws, key, jnp.zeros((), x_dtype), jnp.zeros((), weight.dtype))


@jax.custom_vjp
def _int8_linear(x, weight, key):
    return _int8_forward(x, weight, key)[0]


def _int8_grad_operands(grad, xs, ws, seeds):
    rows, outputs = grad.shape
    if outputs not in (192, 576, 1024):
        dy, dys = _int8_pack(grad, ws, seeds[0], 1)
        weighted, scales = _int8_pack(grad, xs, seeds[1], 2)
        return dy, dys, weighted, scales
    chunk = _chunk_size(rows)
    groups = (rows + chunk - 1) // chunk
    layout = (
        jax.ShapeDtypeStruct((rows, outputs), jnp.int8),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((groups * chunk, outputs), jnp.int8),
        jax.ShapeDtypeStruct((groups * outputs,), jnp.float32),
    )
    _, _, dual = register_kata_train_int8()
    return jax.ffi.ffi_call(dual, layout)(grad, xs, ws, seeds)


def _int8_backward(saved, grad):
    xq, xs, wq, ws, key, x_token, weight_token = saved
    rows, cols = xq.shape
    outputs = grad.shape[1]
    seeds = jax.random.bits(key, (2,), jnp.uint32)
    # dX = (dY * W_scale) @ W_int. Quantize the bracket per token.
    dy, dys, weighted, scales = _int8_grad_operands(grad, xs, ws, seeds)
    dx = _int8_product(dy, wq.T, dys, jnp.ones((cols,), jnp.float32), x_token.dtype)
    # dW = X_int.T @ (dY * X_scale). Split the long contraction so the
    # int32 dot is bounded and each output channel has a local dY scale.
    chunk = _chunk_size(rows)
    groups = (rows + chunk - 1) // chunk
    x_chunks = jnp.pad(xq, ((0, groups * chunk - rows), (0, 0))).reshape(groups, chunk, cols)
    dy_chunks = weighted.reshape(groups, chunk, outputs)
    partials = jax.lax.dot_general(
        x_chunks, dy_chunks, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.int32,
    )
    dw = jnp.sum(partials.astype(jnp.float32) * scales.reshape(groups, 1, outputs), axis=0)
    return dx, dw.astype(weight_token.dtype), None


_int8_linear.defvjp(_int8_forward, _int8_backward)


def _switchback_pack(x):
    return _int8_pack(x, jnp.ones(1, jnp.float32), jnp.uint32(0), 0)


def _switchback_forward(x, weight):
    # SwitchBackQ uses per-row activations and per-output-channel weights.
    xq, xs = _switchback_pack(x)
    wq, ws = _switchback_pack(weight.T)
    return _int8_product(xq, wq, xs, ws, x.dtype), (x, weight)


@jax.custom_vjp
def _switchback(x, weight):
    return _switchback_forward(x, weight)[0]


def _switchback_backward(saved, grad):
    x, weight = saved
    # The transposed weight has its own per-input-channel scale for dX.
    dyq, dys = _switchback_pack(grad)
    wtq, wts = _switchback_pack(weight)
    dx = _int8_product(dyq, wtq, dys, wts, x.dtype)
    dw = jnp.matmul(x.T, grad, preferred_element_type=jnp.float32)
    return dx, dw.astype(weight.dtype)


_switchback.defvjp(_switchback_forward, _switchback_backward)


def training_linear(x, weight, key, mode="nvfp4"):
    """Project x[..., C] by weight[C, N] with the selected forward and backward precision."""
    if mode not in ("nvfp4", "mxfp8", "int8", "int8_switchback"):
        raise ValueError(f"Unsupported training precision: {mode!r}")
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[0]:
        raise ValueError("Expected x[..., C] and weight[C, N]")
    if weight.shape[0] % 32 or weight.shape[1] % 32:
        raise ValueError("Low-precision training projection widths must be multiples of 32")
    if x.dtype not in (jnp.bfloat16, jnp.float32) or weight.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError("Low-precision training expects BF16 or FP32 activations and weights")
    if x.size == 0 or weight.shape[1] == 0:
        return jnp.matmul(x, weight.astype(x.dtype))
    flat = x.reshape(-1, x.shape[-1])
    if mode in ("int8", "int8_switchback"):
        if max(weight.shape) > np.iinfo(np.int32).max // (127 * 127):
            raise ValueError("Width exceeds the signed INT8 dot accumulation limit")
        y = _switchback(flat, weight) if mode == "int8_switchback" else _int8_linear(flat, weight, key)
    else:
        y = _linear(flat, weight, key, mode)
    return y.reshape(*x.shape[:-1], weight.shape[-1])
