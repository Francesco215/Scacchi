"""Fused signed-INT8 training sublayers for the flat KataTransformer (192 channels, SM 12.0).

The kernels live in their own shared library so a header edit rebuilds in seconds.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache, partial
import hashlib
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from ._library import FLAGS, REPO, compute_capability, cuda_include, find_nvcc


def partial_custom_vjp(fn):
    """custom_vjp whose last two arguments (eps, stochastic) are static."""
    return jax.custom_vjp(fn, nondiff_argnums=(7, 8))

HERE = Path(__file__).parent
SOURCES = [HERE / "kata_fused_ffi.cu"]
HEADERS = [HERE / "kata_fused.cuh", HERE / "kata_fused_infer.cuh"]
CHANNELS = 192
GROUP = 64


def build() -> Path:
    nvcc = find_nvcc()
    arch = compute_capability()
    if arch != "120a":
        raise ValueError("The fused INT8 training kernels require CUDA compute capability 12.0")
    version = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout
    digest = hashlib.sha256()
    for part in (*(p.read_bytes() for p in (*SOURCES, *HEADERS)), version.encode(), " ".join(FLAGS).encode()):
        digest.update(part)
    directory = REPO / "outputs" / "native_fused" / digest.hexdigest()[:16]
    library = directory / "kata_fused.so"
    if library.is_file():
        return library
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"kata_fused.{os.getpid()}.so"
    command = [
        str(nvcc), *FLAGS, f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{jax.ffi.include_dir()}", f"-I{cuda_include(nvcc)}",
        *(str(source) for source in SOURCES), "-o", str(temporary),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError("kata_fused build failed: " + " ".join(command) + "\n" + detail) from error
    (directory / "build.log").write_text(result.stderr)
    temporary.replace(library)
    return library


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    return ctypes.cdll.LoadLibrary(str(build()))


@lru_cache(maxsize=None)
def _target(symbol: str) -> str:
    name = "scacchi_" + symbol
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(_library(), symbol)), platform="CUDA", api_version=1)
    return name


def quantize_rows(w: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Signed INT8 with one scale per row: w[r, k] ~ q[r, k] * scale[r]."""
    w = w.astype(jnp.float32)
    peak = jnp.max(jnp.abs(w), axis=1)
    scale = jnp.where(peak > 0, peak / 127.0, 1.0)
    return jnp.round(w / scale[:, None]).astype(jnp.int8), scale


def pair_gate_up(gate_rows: jax.Array, up_rows: jax.Array) -> jax.Array:
    """[F, ...] gate rows and up rows -> [2F, ...] as [64 gate | 64 up] per hidden group."""
    hidden = gate_rows.shape[0]
    groups = hidden // GROUP
    tail = gate_rows.shape[1:]
    return jnp.concatenate(
        [gate_rows.reshape((groups, GROUP, *tail)), up_rows.reshape((groups, GROUP, *tail))], axis=1
    ).reshape((2 * hidden, *tail))


def unpair_gate_up(paired: jax.Array) -> tuple[jax.Array, jax.Array]:
    hidden = paired.shape[0] // 2
    groups = hidden // GROUP
    tail = paired.shape[1:]
    blocks = paired.reshape((groups, 2, GROUP, *tail))
    return blocks[:, 0].reshape((hidden, *tail)), blocks[:, 1].reshape((hidden, *tail))


def operand_panels(block: jax.Array) -> jax.Array:
    """[..., rows, K] bytes -> [..., K / 32, rows, 32] in the layout the kernels keep in shared memory.

    The two 16-byte halves are swapped on rows 4..7 of every 8, so one ldmatrix reads 8 rows from 8 banks.
    Storing weights this way in global memory makes every load a straight copy of aligned 128-byte lines.
    """
    rows, width = block.shape[-2], block.shape[-1]
    panels = jnp.swapaxes(block.reshape(block.shape[:-1] + (width // 32, 32)), -3, -2)
    swap = ((jnp.arange(rows) >> 2) & 1).astype(bool)[:, None]
    return jnp.where(swap, jnp.concatenate([panels[..., 16:], panels[..., :16]], axis=-1), panels)


class FfnWeights:
    """Quantized forward operands of one FFN sublayer (`*_q` row-major, the others packed for the kernel)."""

    def __init__(self, w_gate, w_up, w_down):
        # Flax kernels are [in, out]; the kernels want one row per output channel.
        self.wgu_q, self.sgu = quantize_rows(pair_gate_up(w_gate.T, w_up.T))  # [2F, 192]
        self.wd_q, self.sd = quantize_rows(w_down.T)                          # [192, F]
        hidden = self.wd_q.shape[1]
        groups = hidden // GROUP
        self.wgu = operand_panels(self.wgu_q.reshape((groups, 128, CHANNELS))).reshape((2 * hidden, CHANNELS))
        self.wd = operand_panels(jnp.swapaxes(self.wd_q.reshape((CHANNELS, groups, GROUP)), 0, 1)).reshape((CHANNELS, hidden))


class FfnGradWeights:
    """Quantized operands of the two input-gradient products (transposed, with their own row scales)."""

    def __init__(self, w_gate, w_up, w_down):
        self.wdt_q, self.swdt = quantize_rows(w_down)                              # [F, 192], row = hidden channel
        self.wgt_q, self.swgt = quantize_rows(pair_gate_up(w_gate.T, w_up.T).T)    # [192, 2F], row = input channel
        hidden = self.wdt_q.shape[0]
        groups = hidden // GROUP
        self.wdt = operand_panels(self.wdt_q.reshape((groups, GROUP, CHANNELS))).reshape((hidden, CHANNELS))
        self.wgt = operand_panels(jnp.swapaxes(self.wgt_q.reshape((CHANNELS, groups, 128)), 0, 1)).reshape((CHANNELS, 2 * hidden))


@lru_cache(maxsize=1)
def sm_count() -> int:
    fn = _library().ScacchiKataFusedSmCount
    fn.restype = ctypes.c_int
    return int(fn())


def _chunk_tiles(tiles: int, chunk_tiles: int | None) -> int:
    """Tiles per weight-gradient chunk. Two tiles per SM keeps the quantized operands near the L2 cache
    between the kernel that writes them and the one that contracts them, and halves the launches."""
    return min(tiles, 2 * sm_count() if chunk_tiles is None else int(chunk_tiles))


def _dw_splits(channels: int, chunk_tiles: int, block: int = 128) -> int:
    blocks = channels // block
    return max(1, min(sm_count() // blocks, chunk_tiles))


def ffn_forward(x, gamma, beta, weights: FfnWeights, eps: float = 1e-5):
    """x[M, 192] bf16 -> (y, saved). y = x + FFN(x) with signed INT8 gate/up and down products."""
    rows = x.shape[0]
    hidden2 = weights.wgu.shape[0]
    layout = (
        jax.ShapeDtypeStruct((rows, CHANNELS), jnp.bfloat16),
        jax.ShapeDtypeStruct((-(-rows // 128) * 128, CHANNELS), jnp.int8),   # weight-gradient tile layout
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((rows, hidden2), jnp.uint8),
    )
    call = jax.ffi.ffi_call(_target("ScacchiKataFusedFfnFwd"), layout)
    y, xnq, sx, rstd, gu = call(
        x, gamma.astype(jnp.float32), beta.astype(jnp.float32),
        weights.wgu, weights.sgu, weights.wd, weights.sd, eps=np.float32(eps),
    )
    return y, (xnq, sx, rstd, gu)


def ffn_backward(dy, saved, weights: FfnGradWeights, seed, *, stochastic: bool = True, chunk_tiles: int | None = None):
    """Cotangent dy[M, 192] of the FFN branch -> (dxn, dW_gate_up[2F, 192] paired rows, dW_down[F, 192]).

    dxn is the cotangent of xn = RMSNorm(x) * gamma + beta; the caller applies the RMSNorm backward.
    """
    xnq, sx, _, gu = saved
    rows = dy.shape[0]
    hidden = weights.wdt.shape[0]
    tiles = -(-rows // 128)
    chunk = _chunk_tiles(tiles, chunk_tiles)
    groups = hidden // GROUP
    partial = CHANNELS * _dw_splits(2 * hidden, chunk) * 2 * hidden
    layout = (
        jax.ShapeDtypeStruct((rows, CHANNELS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2 * hidden, CHANNELS), jnp.float32),
        jax.ShapeDtypeStruct((2 * hidden, CHANNELS), jnp.float32),      # one half per digit of S'
        jax.ShapeDtypeStruct((chunk * 128, CHANNELS), jnp.int8),
        jax.ShapeDtypeStruct((chunk * 128, 2 * hidden), jnp.int8),
        jax.ShapeDtypeStruct((chunk * 2 * groups,), jnp.float32),
        jax.ShapeDtypeStruct((chunk * 128, 2 * hidden), jnp.int8),
        jax.ShapeDtypeStruct((chunk * groups,), jnp.float32),
        jax.ShapeDtypeStruct((partial,), jnp.float32),
    )
    call = jax.ffi.ffi_call(_target("ScacchiKataFusedFfnBwd"), layout)
    out = call(
        dy, sx, gu, xnq, weights.wdt, weights.swdt, weights.wgt, weights.swgt, jnp.asarray(seed, jnp.uint32),
        chunk_tiles=np.int64(chunk), stochastic=np.int64(1 if stochastic else 0),
    )
    return out[0], out[1], out[2][:hidden] + out[2][hidden:], out[3:]


def rmsnorm(x, gamma, beta, eps):
    """The model's RMSNorm in float32 (flax returns it cast to the input dtype)."""
    xf = x.astype(jnp.float32)
    return xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps) * gamma + beta


def _ffn_fwd(x, gamma, beta, w_gate, w_up, w_down, seed, eps, stochastic):
    weights = FfnWeights(w_gate, w_up, w_down)
    y, saved = ffn_forward(x, gamma, beta, weights, eps)
    return y, (x, gamma, beta, w_gate, w_up, w_down, saved, seed)


@partial_custom_vjp
def _ffn(x, gamma, beta, w_gate, w_up, w_down, seed, eps, stochastic):
    return _ffn_fwd(x, gamma, beta, w_gate, w_up, w_down, seed, eps, stochastic)[0]


def _ffn_bwd(eps, stochastic, residuals, dy):
    x, gamma, beta, w_gate, w_up, w_down, saved, seed = residuals
    dxn, dwgu, dwd, _ = ffn_backward(dy, saved, FfnGradWeights(w_gate, w_up, w_down), seed, stochastic=stochastic)
    _, norm_vjp = jax.vjp(lambda a, g, b: rmsnorm(a, g, b, eps), x, gamma, beta)
    dx_norm, dgamma, dbeta = norm_vjp(dxn.astype(jnp.float32))
    dx = (dy.astype(jnp.float32) + dx_norm.astype(jnp.float32)).astype(x.dtype)
    dw_gate_rows, dw_up_rows = unpair_gate_up(dwgu)
    return (dx, dgamma, dbeta, dw_gate_rows.T.astype(w_gate.dtype), dw_up_rows.T.astype(w_up.dtype),
            dwd.astype(w_down.dtype), None)


_ffn.defvjp(_ffn_fwd, _ffn_bwd)


def ffn_residual(x, gamma, beta, w_gate, w_up, w_down, key, *, eps: float = 1e-5, stochastic: bool = True):
    """x + FFN(x) for x[..., 192] bf16 with signed INT8 forward, input-gradient and weight-gradient products.

    gamma/beta are the RMSNorm affine, w_gate/w_up are [192, F] and w_down is [F, 192] (flax layout).
    `key` seeds the stochastic rounding of the backward operands.
    """
    seed = jax.random.bits(key, (), jnp.uint32)
    flat = x.reshape((-1, x.shape[-1]))
    return _ffn(flat, gamma, beta, w_gate, w_up, w_down, seed, float(eps), bool(stochastic)).reshape(x.shape)


QKV = 3 * CHANNELS
QKV_BLOCK = 64     # projected channels per weight block of the QKV kernels
DW_ATTN_BLOCK = 64  # channels of the A operand per CTA of the attention weight-gradient products


def qkv_weights(w_qkv):
    """Forward operand of the QKV projection from the flax kernel [192, 576]: one row per projected channel."""
    q, scale = quantize_rows(w_qkv.T)
    return operand_panels(q.reshape((QKV // QKV_BLOCK, QKV_BLOCK, CHANNELS))).reshape((QKV, CHANNELS)), scale


def qkv_grad_weights(w_qkv):
    """Operand of dxn = dqkv Wqkv^T: one row per input channel, 64 projected channels per block."""
    q, scale = quantize_rows(w_qkv)
    blocks = jnp.swapaxes(q.reshape((CHANNELS, QKV // QKV_BLOCK, QKV_BLOCK)), 0, 1)
    return operand_panels(blocks).reshape((CHANNELS, QKV)), scale


def out_weights(w_out):
    """Forward operand of the output projection from the flax kernel [192, 192]: one row per output channel."""
    q, scale = quantize_rows(w_out.T)
    return operand_panels(q).reshape((CHANNELS, CHANNELS)), scale


def out_grad_weights(w_out):
    """Operand of d attended = dy Wout^T: one row per attended channel."""
    q, scale = quantize_rows(w_out)
    return operand_panels(q).reshape((CHANNELS, CHANNELS)), scale


def qkv_forward(x, gamma, beta, w_qkv, eps: float = 1e-5, packed=None):
    """x[M, 192] bf16 -> (qkv[M, 576] bf16, saved): qkv = (RMSNorm(x) * gamma + beta) @ w_qkv in signed INT8.

    `packed` is the result of qkv_weights(w_qkv) when the caller quantizes the weights once for many calls.
    """
    rows = x.shape[0]
    w, sw = qkv_weights(w_qkv) if packed is None else packed
    layout = (
        jax.ShapeDtypeStruct((rows, QKV), jnp.bfloat16),
        jax.ShapeDtypeStruct((-(-rows // 128) * 128, CHANNELS), jnp.int8),   # weight-gradient tile layout
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
    )
    qkv, xnq, sx, rstd = jax.ffi.ffi_call(_target("ScacchiKataFusedQkvFwd"), layout)(
        x, gamma.astype(jnp.float32), beta.astype(jnp.float32), w, sw, eps=np.float32(eps))
    return qkv, (xnq, sx, rstd)


def qkv_backward(dqkv, saved, w_qkv, seed, *, stochastic: bool = True, chunk_tiles: int | None = None):
    """Cotangent dqkv[M, 576] -> (dxn[M, 192], dW[576, 192] with one row per projected channel, scratch)."""
    xnq, sx, _ = saved
    rows = dqkv.shape[0]
    tiles = -(-rows // 128)
    chunk = _chunk_tiles(tiles, chunk_tiles)
    wt, swt = qkv_grad_weights(w_qkv)
    layout = (
        jax.ShapeDtypeStruct((rows, CHANNELS), jnp.bfloat16),
        jax.ShapeDtypeStruct((QKV, CHANNELS), jnp.float32),
        jax.ShapeDtypeStruct((chunk * 128, QKV), jnp.int8),
        jax.ShapeDtypeStruct((chunk * (QKV // QKV_BLOCK),), jnp.float32),
        jax.ShapeDtypeStruct((_dw_splits(QKV, chunk, DW_ATTN_BLOCK) * QKV * CHANNELS,), jnp.float32),
    )
    out = jax.ffi.ffi_call(_target("ScacchiKataFusedQkvBwd"), layout)(
        dqkv, sx, xnq, wt, swt, jnp.asarray(seed, jnp.uint32),
        chunk_tiles=np.int64(chunk), stochastic=np.int64(1 if stochastic else 0))
    return out[0], out[1], out[2:]


def out_forward(attended, x, w_out, packed=None):
    """x + attended @ w_out for [M, 192] bf16 rows, the product in signed INT8 (`packed`: out_weights(w_out))."""
    w, sw = out_weights(w_out) if packed is None else packed
    layout = jax.ShapeDtypeStruct(x.shape, jnp.bfloat16)
    return jax.ffi.ffi_call(_target("ScacchiKataFusedOutFwd"), layout)(attended, x, w, sw)


def out_backward(dy, attended, w_out, seed, *, stochastic: bool = True, chunk_tiles: int | None = None):
    """Cotangent dy[M, 192] of the sublayer output -> (d attended, dW[192, 192] in the flax layout, scratch)."""
    rows = dy.shape[0]
    tiles = -(-rows // 128)
    chunk = _chunk_tiles(tiles, chunk_tiles)
    wt, swt = out_grad_weights(w_out)
    layout = (
        jax.ShapeDtypeStruct((rows, CHANNELS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2 * CHANNELS, CHANNELS), jnp.float32),    # one half per digit of the attended operand
        jax.ShapeDtypeStruct((chunk * 128, CHANNELS), jnp.int8),
        jax.ShapeDtypeStruct((chunk * 128, 2 * CHANNELS), jnp.int8),
        jax.ShapeDtypeStruct((2 * chunk,), jnp.float32),
        jax.ShapeDtypeStruct((_dw_splits(2 * CHANNELS, chunk, DW_ATTN_BLOCK) * 2 * CHANNELS * CHANNELS,), jnp.float32),
    )
    out = jax.ffi.ffi_call(_target("ScacchiKataFusedOutBwd"), layout)(
        dy, attended, wt, swt, jnp.asarray(seed, jnp.uint32),
        chunk_tiles=np.int64(chunk), stochastic=np.int64(1 if stochastic else 0))
    return out[0], out[1][:CHANNELS] + out[1][CHANNELS:], out[2:]


def _qkv_fwd(x, gamma, beta, w_qkv, seed, eps, stochastic):
    qkv, saved = qkv_forward(x, gamma, beta, w_qkv, eps)
    return qkv, (x, gamma, beta, w_qkv, saved, seed)


@partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _qkv(x, gamma, beta, w_qkv, seed, eps, stochastic):
    return _qkv_fwd(x, gamma, beta, w_qkv, seed, eps, stochastic)[0]


def _qkv_bwd(eps, stochastic, residuals, dqkv):
    x, gamma, beta, w_qkv, saved, seed = residuals
    dxn, dw, _ = qkv_backward(dqkv, saved, w_qkv, seed, stochastic=stochastic)
    _, norm_vjp = jax.vjp(lambda a, g, b: rmsnorm(a, g, b, eps), x, gamma, beta)
    dx, dgamma, dbeta = norm_vjp(dxn.astype(jnp.float32))
    return dx.astype(x.dtype), dgamma, dbeta, dw.T.astype(w_qkv.dtype), None


_qkv.defvjp(_qkv_fwd, _qkv_bwd)


def _out_fwd(attended, x, w_out, seed, stochastic):
    return out_forward(attended, x, w_out), (attended, w_out, seed)


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def _out(attended, x, w_out, seed, stochastic):
    return _out_fwd(attended, x, w_out, seed, stochastic)[0]


def _out_bwd(stochastic, residuals, dy):
    attended, w_out, seed = residuals
    datt, dw, _ = out_backward(dy, attended, w_out, seed, stochastic=stochastic)
    return datt, dy, dw.astype(w_out.dtype), None


_out.defvjp(_out_fwd, _out_bwd)


def qkv_projection(x, gamma, beta, w_qkv, key, *, eps: float = 1e-5, stochastic: bool = True):
    """(RMSNorm(x) * gamma + beta) @ w_qkv for x[M, 192] bf16 and the flax kernel w_qkv[192, 576]."""
    return _qkv(x, gamma, beta, w_qkv, jax.random.bits(key, (), jnp.uint32), float(eps), bool(stochastic))


def out_projection_residual(attended, x, w_out, key, *, stochastic: bool = True):
    """x + attended @ w_out for [M, 192] bf16 rows and the flax kernel w_out[192, 192]."""
    return _out(attended, x, w_out, jax.random.bits(key, (), jnp.uint32), bool(stochastic))


def rotary_trig(frequencies, height: int, width: int):
    """(cos, sin) of the rotary angle: [positions, heads, 16, 2], the model's coordinate convention."""
    positions = jnp.arange(height * width)
    x = (positions % width).astype(jnp.float32) - (width - 1) / 2
    y = (positions // width).astype(jnp.float32) - (height - 1) / 2
    angle = x[:, None, None] * frequencies[None, :, :, 0] + y[:, None, None] * frequencies[None, :, :, 1]
    return jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)


def attention_forward(qkv, affine, trig, eps: float = 1e-5):
    """qkv[B, S, 3, 6, 32] bf16 -> attended[B, S, 6, 32]: Q/K RMSNorm + affine, 2D rotary embedding, attention."""
    batch, positions, _, heads, dim = qkv.shape
    layout = jax.ShapeDtypeStruct((batch * positions, heads * dim), qkv.dtype)
    out = jax.ffi.ffi_call(_target("ScacchiKataFusedAttnFwd"), layout)(
        qkv.reshape((batch * positions, 3 * heads * dim)), affine.astype(jnp.float32),
        trig.astype(jnp.float32).reshape((positions * heads, dim)),
        positions=np.int64(positions), eps=np.float32(eps),
    )
    return out.reshape((batch, positions, heads, dim))


def attention_backward(dout, qkv, affine, trig, seed, width: int, eps: float = 1e-5, *, stochastic: bool = True):
    """Cotangent of the attended values -> (dqkv, daffine[4, 32], dangle_xy[heads, 16, 2]).

    dangle_xy is the cotangent of the rotary angle contracted with the centred board coordinates,
    which is the cotangent of the learned frequencies.
    """
    batch, positions, _, heads, dim = qkv.shape
    grid = min(batch, sm_count())
    layout = (
        jax.ShapeDtypeStruct((batch * positions, 3 * heads * dim), qkv.dtype),
        jax.ShapeDtypeStruct((grid * 192, 32), jnp.float32),
    )
    dqkv, partial = jax.ffi.ffi_call(_target("ScacchiKataFusedAttnBwd"), layout)(
        qkv.reshape((batch * positions, 3 * heads * dim)), affine.astype(jnp.float32),
        trig.astype(jnp.float32).reshape((positions * heads, dim)),
        dout.astype(qkv.dtype).reshape((batch * positions, heads * dim)), jnp.asarray(seed, jnp.uint32),
        positions=np.int64(positions), width=np.int64(width), eps=np.float32(eps),
        stochastic=np.int64(1 if stochastic else 0),
    )
    # Thread t of a CTA owns dimensions c * 8 .. c * 8 + 7 of (projection, head) with t % 48 = projection * 24 + head * 4 + c.
    sums = partial.reshape((grid * 4, 2, heads, 4, 4, 8)).sum(axis=0)        # [projection, head, c, kind, 8]
    affine_sums = sums[:, :, :, :2].sum(axis=1)                              # [projection, c, (scale, bias), 8]
    daffine = affine_sums.transpose((0, 2, 1, 3)).reshape((4, dim))
    dangle = sums[:, :, :2, 2:].sum(axis=0)                                  # [head, c, (x, y), 8]
    dangle = dangle.transpose((0, 1, 3, 2)).reshape((heads, dim // 2, 2))
    return dqkv.reshape(qkv.shape), daffine, dangle


def _attention_fwd(qkv, affine, frequencies, seed, height, width, eps, stochastic):
    trig = rotary_trig(frequencies, height, width)
    return attention_forward(qkv, affine, trig, eps), (qkv, affine, frequencies, trig, seed)


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
def _attention(qkv, affine, frequencies, seed, height, width, eps, stochastic):
    return _attention_fwd(qkv, affine, frequencies, seed, height, width, eps, stochastic)[0]


def _attention_bwd(height, width, eps, stochastic, residuals, dout):
    qkv, affine, frequencies, trig, seed = residuals
    dqkv, daffine, dangle = attention_backward(dout, qkv, affine, trig, seed, width, eps, stochastic=stochastic)
    return dqkv, daffine.astype(affine.dtype), dangle.astype(frequencies.dtype), None


_attention.defvjp(_attention_fwd, _attention_bwd)


def rotary_attention(qkv, affine, frequencies, height: int, width: int, key, *, eps: float = 1e-5, stochastic: bool = True):
    """Drop-in for kata_rotary_attention.rotary_attention with signed INT8 scores and FP8 value products.

    qkv is [B, height * width, 3, 6, 32] bf16, affine [4, 32] (Q scale, Q bias, K scale, K bias) and
    frequencies [6, 16, 2]. `key` seeds the stochastic rounding of the score cotangents.
    """
    if qkv.ndim != 5 or qkv.shape[2:] != (3, 6, 32) or qkv.shape[1] != height * width or qkv.shape[1] > 96:
        raise ValueError("fused attention expects [B, height * width <= 96, 3, 6 heads, 32] QKV")
    if qkv.dtype != jnp.bfloat16:
        raise ValueError("fused attention expects BF16 QKV")
    seed = jax.random.bits(key, (), jnp.uint32)
    return _attention(qkv, affine, frequencies, seed, int(height), int(width), float(eps), bool(stochastic))


def attention_residual(x, gamma, beta, w_qkv, w_out, affine, frequencies, height: int, width: int, key, *,
                       eps: float = 1e-5, qk_eps: float = 1e-5, core: str = "bf16", stochastic: bool = True):
    """x + attention(x) for x[B, height * width, 192] bf16 with fused signed-INT8 projections.

    gamma/beta are the sublayer's RMSNorm affine, w_qkv[192, 576] and w_out[192, 192] flax kernels,
    affine[4, 32] the Q/K norm parameters and frequencies[6, 16, 2] the rotary frequencies. `core`
    selects the kernel between the projections: "bf16" (Pallas) or "int8" (INT8 scores, FP8 values).
    """
    batch, positions, channels = x.shape
    flat = x.reshape((-1, channels))
    k_qkv, k_core, k_out = jax.random.split(key, 3)
    qkv = qkv_projection(flat, gamma, beta, w_qkv, k_qkv, eps=eps, stochastic=stochastic)
    qkv = qkv.reshape((batch, positions, 3, 6, 32))
    if core == "int8":
        attended = rotary_attention(qkv, affine, frequencies, height, width, k_core, eps=qk_eps, stochastic=stochastic)
    elif core == "bf16":
        from .kata_rotary_attention import rotary_attention as bf16_rotary_attention
        attended = bf16_rotary_attention(qkv, affine, frequencies, height, width, qk_eps)
    else:
        raise ValueError(f"unknown attention core {core!r}")
    y = out_projection_residual(attended.reshape((-1, channels)), flat, w_out, k_out, stochastic=stochastic)
    return y.reshape(x.shape)


# ------------------------------------------------------------------------------------------------
# Inference: an evaluator for search whose trunk runs on the fused INT8 kernels.
# ------------------------------------------------------------------------------------------------
def supports_fused_trunk(model) -> bool:
    """Flat KataTransformer the fused kernels cover: 192 channels, 6 heads of 32 with QK norm, at most 81 cells."""
    from .kata_tf import supports_kata_tf

    return bool(supports_kata_tf(model) and model.height * model.width <= 81)


WEIGHT_BLOCK = GROUP * CHANNELS + 256   # bytes of one block of the inference weight stream
TRUNK_TABLE = 7 * CHANNELS - 64          # floats of one layer's tables
EDGE_BLOCKS = 3                          # blocks of the stem, and of the heads
HEAD_CHANNELS, VALUE_HIDDEN, MAX_BINS = 48, 128, 16


@jax.tree_util.register_pytree_node_class
class PackedNet:
    """The network's quantized weights in the layout the inference kernel reads (see kata_fused_infer.cuh).

    Arrays: w [3 + L * blocks per layer + 3, WEIGHT_BLOCK] int8 (stem, layers, heads), tables [L, TRUNK_TABLE]
    f32, trig [L * cells * 6, 32] f32 and aux (stem bias and head parameters) f32. The rest is static;
    `edges` says whether the stem and the heads can run inside the kernel for this model.
    """

    STATIC = ("cells", "width", "ffn", "layers", "obs_channels", "actions", "bins", "eps", "qk_eps", "edges")

    def __init__(self, w, tables, trig, aux, **static):
        self.w, self.tables, self.trig, self.aux = w, tables, trig, aux
        for name in self.STATIC:
            setattr(self, name, static[name])

    def tree_flatten(self):
        return (self.w, self.tables, self.trig, self.aux), tuple(getattr(self, name) for name in self.STATIC)

    @classmethod
    def tree_unflatten(cls, static, arrays):
        return cls(*arrays, **dict(zip(cls.STATIC, static)))


def _row_block(codes, scales):
    """[64, 192] codes with their row scales -> one block of the stream."""
    return jnp.concatenate([operand_panels(codes).reshape(-1),
                            jax.lax.bitcast_convert_type(scales.astype(jnp.float32), jnp.int8).reshape(-1)])


def _column_block(codes):
    """[192, 64] codes (row scales live in the layer's table) -> one block of the stream."""
    return jnp.concatenate([operand_panels(codes).reshape(-1), jnp.zeros((256,), jnp.int8)])


def _row_blocks(rows):
    """[n <= 64 * k, 192] float rows -> k blocks, each row with its own INT8 scale; missing rows are zero."""
    count = -(-rows.shape[0] // GROUP) * GROUP
    rows = jnp.concatenate([rows.astype(jnp.float32), jnp.zeros((count - rows.shape[0], CHANNELS), jnp.float32)])
    codes, scales = quantize_rows(rows)
    return [_row_block(codes[i:i + GROUP], scales[i:i + GROUP]) for i in range(0, count, GROUP)]


def pack_net(model) -> PackedNet:
    """Quantize every weight once, in the order the inference kernel consumes them.

    Stem: the 3x3 convolution as 192 rows over (tap, plane). Per layer: for each pair of heads the V, K, Q
    blocks and the pair's slice of the output projection; then for each group of 64 hidden channels the
    gate, up and down blocks, with the codes and scales of the training kernels' forward operands. Heads:
    the three 1x1 convolutions (policy, pooling, value), 48 rows each.
    """
    from .. import binned

    f32 = lambda v: jnp.asarray(v[...] if hasattr(v, "shape") else v, jnp.float32).reshape(-1)  # noqa: E731
    stem = model.conv.kernel[...].astype(jnp.float32)             # [3, 3, planes, 192]
    planes = int(stem.shape[2])
    taps = 9 * planes
    if taps <= CHANNELS:
        stem_rows = jnp.pad(stem.reshape((taps, CHANNELS)).T, ((0, 0), (0, CHANNELS - taps)))
    else:
        stem_rows = jnp.zeros((CHANNELS, CHANNELS), jnp.float32)
    blocks, tables, trig = _row_blocks(stem_rows), [], []
    for block in model.blocks:
        attn, ffn = block.attns[0], block.ffns[0]
        w_qkv = jnp.concatenate([attn.q_proj.kernel[...], attn.k_proj.kernel[...], attn.v_proj.kernel[...]], axis=-1)
        qkv, s_qkv = quantize_rows(w_qkv.T)                       # [576, 192]: one row per projected channel
        out, s_out = quantize_rows(attn.out_proj.kernel[...].T)   # [192, 192]: one row per output channel
        for pair in range(3):
            for part in (2, 1, 0):   # V, K, Q: the order the kernel consumes them
                rows = slice(part * CHANNELS + pair * GROUP, part * CHANNELS + (pair + 1) * GROUP)
                blocks.append(_row_block(qkv[rows], s_qkv[rows]))
            blocks.append(_column_block(out[:, pair * GROUP:(pair + 1) * GROUP]))
        gate, s_gate = quantize_rows(ffn.w_gate.kernel[...].T)    # [F, 192]
        up, s_up = quantize_rows(ffn.w_up.kernel[...].T)
        down, s_down = quantize_rows(ffn.w_down.kernel[...].T)    # [192, F]
        hidden = gate.shape[0]
        for group in range(hidden // GROUP):
            rows = slice(group * GROUP, (group + 1) * GROUP)
            blocks += [_row_block(gate[rows], s_gate[rows]), _row_block(up[rows], s_up[rows]), _column_block(down[:, rows])]
        affine = jnp.stack([attn.q_norm.scale[...], attn.q_norm.bias[...], attn.k_norm.scale[...], attn.k_norm.bias[...]])
        tables.append(jnp.concatenate([f32(v) for v in (
            attn.norm.scale, attn.norm.bias, s_out, affine, ffn.norm.scale, ffn.norm.bias, s_down)]))
        trig.append(rotary_trig(attn.rope_freqs[...].astype(jnp.float32), int(model.height), int(model.width)).reshape((-1, 32)))

    pq, vh = model.policy_q_head, model.value_head
    convs = (pq.conv1p, pq.conv1g, vh.conv1)
    for conv in convs:
        blocks += _row_blocks(conv.kernel[...][0, 0].T)           # [48, 192]: one row per head channel
    bins = int(model.bins.count)
    cells = int(model.height * model.width)
    actions = int(model.num_actions)
    has_pass = pq.pass_policy is not None
    zeros = lambda n: jnp.zeros((n,), jnp.float32)  # noqa: E731
    aux = jnp.concatenate([
        f32(model.conv.bias), f32(model.final_norm.scale), f32(model.final_norm.bias),
        f32(pq.norm_p.scale), f32(pq.norm_p.bias), f32(pq.norm_g.scale), f32(pq.norm_g.bias),
        f32(vh.norm1.scale), f32(vh.norm1.bias),
        f32(pq.linear_g.kernel),                                                         # [96 pooled][48]
        f32(pq.policy_conv.kernel), f32(pq.policy_conv.bias), zeros(15),
        *((f32(pq.pass_policy.kernel), f32(pq.pass_policy.bias)) if has_pass else (zeros(97),)), zeros(15),
        f32(vh.linear1.kernel), f32(vh.linear1.bias),                                    # [96 pooled][128], bias
        f32(pq.q_conv.kernel[...][0, 0].T), f32(pq.q_conv.bias),                         # [K][48], bias
        *((f32(pq.pass_q.kernel[...].T), f32(pq.pass_q.bias)) if has_pass else (zeros(bins * 97),)),
        f32(vh.out.kernel[...].T), f32(vh.out.bias),                                     # [K][128], bias
        f32(binned.support(model.bins)),
    ])
    first = model.blocks[0]
    eps = float(first.attns[0].norm.eps)
    head_shapes_ok = (all(int(c.kernel[...].shape[-1]) == HEAD_CHANNELS for c in convs)
                      and int(vh.linear1.kernel[...].shape[-1]) == VALUE_HIDDEN)
    same_eps = all(float(n.eps) == eps for n in (model.final_norm, pq.norm_p, pq.norm_g, vh.norm1))
    # In the kernel the stem and heads see the planes as given: a model that canonicalizes Hex colours keeps them in XLA.
    edges = bool(not model.canonicalize_hex_color and taps <= CHANNELS and 2 <= bins <= MAX_BINS and head_shapes_ok
                 and same_eps and actions in (cells, cells + 1))
    return PackedNet(
        jnp.stack(blocks), jnp.stack(tables), jnp.concatenate(trig), aux,
        cells=cells, width=int(model.width), ffn=int(first.ffns[0].w_down.kernel[...].shape[0]), layers=len(model.blocks),
        obs_channels=planes - 1, actions=actions, bins=bins, eps=eps, qk_eps=float(first.attns[0].q_norm.eps), edges=edges,
    )


def _net_call(packed: PackedNet, *, obs=None, x=None, heads: bool, layers: int | None = None, attention: bool = True):
    """One launch of the inference kernel: from `obs` (stem) or the stream `x`, to the beliefs (heads) or the stream."""
    stem = obs is not None
    batch = int(obs.shape[0] if stem else x.shape[0])
    cells = packed.cells
    if stem:
        obs_arg = obs.astype(jnp.bool_).reshape((batch, cells * packed.obs_channels))
        x_arg = jnp.zeros((1, CHANNELS), jnp.bfloat16)
    else:
        if x.shape[1:] != (cells, CHANNELS) or x.dtype != jnp.bfloat16:
            raise ValueError("the fused inference kernel expects a [B, cells, 192] BF16 stream")
        obs_arg = jnp.zeros((1, 1), jnp.bool_)
        x_arg = x.reshape((batch * cells, CHANNELS))
    layout = (
        jax.ShapeDtypeStruct((1, CHANNELS) if heads else (batch * cells, CHANNELS), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, packed.actions) if heads else (1, 1), jnp.float32),
        jax.ShapeDtypeStruct((batch,) if heads else (1,), jnp.float32),
        jax.ShapeDtypeStruct((batch, packed.bins) if heads else (1, 1), jnp.float32),
        jax.ShapeDtypeStruct((batch, packed.actions, packed.bins) if heads else (1, 1, 1), jnp.float32),
    )
    y, logits, value, value_probs, action_probs = jax.ffi.ffi_call(_target("ScacchiKataFusedNetFwd"), layout)(
        obs_arg, x_arg, packed.w, packed.tables, packed.trig, packed.aux,
        boards=np.int64(batch), positions=np.int64(cells), width=np.int64(packed.width), ffn=np.int64(packed.ffn),
        obs_channels=np.int64(packed.obs_channels), actions=np.int64(packed.actions), bins=np.int64(packed.bins),
        eps=np.float32(packed.eps), qk_eps=np.float32(packed.qk_eps), attention=np.int64(1 if attention else 0),
        stem=np.int64(1 if stem else 0), heads=np.int64(1 if heads else 0),
        layers=np.int64(packed.layers if layers is None else layers),
    )
    if heads:
        return logits, value, value_probs, action_probs
    return y.reshape((batch, cells, CHANNELS))


def trunk_forward(seq, packed: PackedNet, *, attention: bool = True, layers: int | None = None):
    """seq[B, cells, 192] bf16 -> the trunk's output, every layer in one board-resident kernel."""
    return _net_call(packed, x=seq, heads=False, layers=layers, attention=attention)


def stem_forward(observation, packed: PackedNet, *, layers: int = 0):
    """Observation planes -> the BF16 stream after the stem and the first `layers` layers."""
    return _net_call(packed, obs=observation, heads=False, layers=layers)


def heads_forward(seq, packed: PackedNet, *, layers: int = 0):
    """A BF16 stream -> (policy logits, value, value belief, Q beliefs): the first `layers` layers, then the heads."""
    return _net_call(packed, x=seq, heads=True, layers=layers)


def net_forward(observation, packed: PackedNet):
    """Observation planes [B, H, W, planes] -> (policy logits [B, A], value [B], value belief [B, K], Q beliefs [B, A, K])."""
    if not packed.edges:
        raise ValueError("this model's stem and heads cannot run inside the fused kernel")
    return _net_call(packed, obs=observation, heads=True)


def _chain_trunk(model):
    """The trunk as a chain of the training kernels' forward passes, weights quantized once.

    Slower than one board-resident kernel (activations cross global memory between kernels), but the
    same arithmetic: it is the reference the fused inference kernel is checked against.
    """
    side_y, side_x = int(model.height), int(model.width)
    layers = []
    for block in model.blocks:
        attn, ffn = block.attns[0], block.ffns[0]
        w_qkv = jnp.concatenate([attn.q_proj.kernel[...], attn.k_proj.kernel[...], attn.v_proj.kernel[...]], axis=-1)
        layers.append(dict(
            attn_norm=(attn.norm.scale[...].astype(jnp.float32), attn.norm.bias[...].astype(jnp.float32), float(attn.norm.eps)),
            qkv=qkv_weights(w_qkv), out=out_weights(attn.out_proj.kernel[...]),
            affine=jnp.stack([attn.q_norm.scale[...], attn.q_norm.bias[...], attn.k_norm.scale[...], attn.k_norm.bias[...]]).astype(jnp.float32),
            trig=rotary_trig(attn.rope_freqs[...].astype(jnp.float32), side_y, side_x), qk_eps=float(attn.q_norm.eps),
            ffn_norm=(ffn.norm.scale[...].astype(jnp.float32), ffn.norm.bias[...].astype(jnp.float32), float(ffn.norm.eps)),
            ffn=FfnWeights(ffn.w_gate.kernel[...], ffn.w_up.kernel[...], ffn.w_down.kernel[...]),
        ))

    def trunk(seq):
        batch, positions, channels = seq.shape
        x = seq.reshape((-1, channels))
        for layer in layers:
            gamma, beta, eps = layer["attn_norm"]
            qkv, _ = qkv_forward(x, gamma, beta, None, eps, packed=layer["qkv"])
            attended = attention_forward(qkv.reshape((batch, positions, 3, 6, 32)), layer["affine"], layer["trig"], layer["qk_eps"])
            x = out_forward(attended.reshape((-1, channels)), x, None, packed=layer["out"])
            gamma, beta, eps = layer["ffn_norm"]
            x, _ = ffn_forward(x, gamma, beta, layer["ffn"], eps)
        return x.reshape(seq.shape)

    return trunk


def make_kata_fused_evaluator(model, trunk: str = "board", edges: str = "kernel"):
    """`play_search` evaluator for the flat KataTransformer on the fused INT8 kernels.

    trunk "board" is the board-resident inference kernel; "chain" strings the training kernels' forward
    passes together between an XLA stem and XLA heads, as a reference.

    edges says which of the stem and the heads run inside the board kernel: "kernel" both (one launch from
    observation planes to beliefs), "heads" the heads only (the stem stays an XLA convolution, exact in
    BF16, where the kernel's has INT8 weights), "xla" neither. A model that canonicalizes Hex colours always
    keeps both in XLA.
    """
    from .. import binned
    from ..network import _canonicalize_hex_obs
    from ..play_search import EvaluatorOutput

    if not supports_fused_trunk(model):
        raise ValueError("the fused INT8 trunk needs a flat KataTransformer with 192 channels, 6 heads and at most 81 cells")
    if edges not in ("kernel", "heads", "xla"):
        raise ValueError(f"unknown choice of fused edges {edges!r}")
    # Weights are quantized here, once per search phase: the evaluator body runs inside the search loop.
    support = jnp.asarray(binned.support(model.bins))
    packed = pack_net(model) if trunk == "board" else None
    if packed is None or not packed.edges:
        edges = "xla"
    if trunk == "board":
        run_trunk = lambda seq: trunk_forward(seq, packed)  # noqa: E731
    elif trunk == "chain":
        run_trunk = _chain_trunk(model)
    else:
        raise ValueError(f"unknown fused trunk {trunk!r}")

    def beliefs(logits, value, value_probs, action_probs):
        return EvaluatorOutput(logits=logits, value=value, alpha_v=value_probs, alpha_q=action_probs, support=support)

    def evaluator(observation):
        if edges == "kernel":
            return beliefs(*net_forward(observation, packed))
        x_in, is_white = _canonicalize_hex_obs(observation, enabled=model.canonicalize_hex_color, num_actions=model.num_actions)
        h = model.conv(x_in.astype(model.dtype))
        batch, height, width, channels = h.shape
        seq = h.reshape((batch, height * width, channels))
        if edges == "heads":
            return beliefs(*heads_forward(seq, packed, layers=packed.layers))
        h = jax.nn.silu(model.final_norm(run_trunk(seq))).reshape((batch, height, width, channels))
        logits, q_logits = model.policy_q_head(h, is_white=is_white)
        value_probs = binned.from_logits(model.value_head(h))
        return beliefs(logits.astype(jnp.float32), 2.0 * binned.mean(value_probs, support) - 1.0, value_probs,
                       binned.from_logits(q_logits))

    evaluator.kernel = "int8_fused"  # type: ignore[attr-defined]
    evaluator.support = support  # type: ignore[attr-defined]
    return evaluator
