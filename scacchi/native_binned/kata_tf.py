"""Pack and invoke the SMEM-resident INT8 + FP8-FlashAttention megakernel for flat AZKataTransformerBinnedNet."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .network import CACHE_SLOTS, PositionCache

KATA_TF_CH = 192
KATA_TF_HEADS = 6
KATA_TF_HEAD_DIM = 32
KATA_TF_SM120_BCHUNK = 1024

# SM 12.0a Blackwell precision modes: (attn_prec, ffn_prec, last_mxfp8)
# prec IDs: 0=NVFP4_46, 1=MXFP8, 2=NVFP4_RTN
SM120_MODES: dict[str, tuple[int, int, int]] = {
    "mxfp8": (1, 1, 0),
    "nvfp4": (0, 0, 0),
    "nvfp4_rtn": (2, 2, 0),
    "nvfp4_ffn": (1, 0, 0),
    "nvfp4_l3": (0, 0, 1),
    "nvfp4_ffn_l3": (1, 0, 1),
}


@jax.tree_util.register_pytree_node_class
class PackedKataTfSm120(NamedTuple):
    stem_w: jax.Array           # [192, stem_k_pad] bf16
    stem_b: jax.Array           # [192] f32
    attn_norm_sb: jax.Array     # [L, 2, 192] f32
    ffn_norm_sb: jax.Array      # [L, 2, 192] f32
    qk_norm_sb: jax.Array       # [L, 4, 32] f32
    rope_cs: jax.Array          # [L, 6, cells, 16, 2] f32 precomputed (cos, sin)
    w_qkv_data: jax.Array       # flat uint8
    w_qkv_sf: jax.Array         # flat uint8
    w_qkv_outer: jax.Array      # [L, 3, 192] f32
    w_out_data: jax.Array       # flat uint8
    w_out_sf: jax.Array         # flat uint8
    w_out_outer: jax.Array      # [L, 192] f32
    w_gu_data: jax.Array        # flat uint8
    w_gu_sf: jax.Array          # flat uint8
    w_gu_outer: jax.Array       # [L, 2*FFN] f32
    w_down_data: jax.Array      # flat uint8
    w_down_sf: jax.Array        # flat uint8
    w_down_outer: jax.Array     # [L, 192] f32
    qkv_fp8_scales: jax.Array   # [L, 14] f32
    final_norm_sb: jax.Array    # [2, 192] f32
    conv1pgv: jax.Array         # [192, 192] bf16
    head_norm_sb: jax.Array     # [6, 48] f32
    linear_g_w: jax.Array       # [96, 48] f32
    pol_w: jax.Array            # [48] f32
    pol_b: jax.Array            # [1] f32
    q_w: jax.Array              # [K, 48] f32
    q_b: jax.Array              # [K] f32
    pass_pol_w: jax.Array       # [96] f32
    pass_pol_b: jax.Array       # [1] f32
    pass_q_w: jax.Array         # [96, K] f32
    pass_q_b: jax.Array         # [K] f32
    val_l1_w: jax.Array         # [96, 128] f32
    val_l1_b: jax.Array         # [128] f32
    val_out_w: jax.Array        # [128, K] f32
    val_out_b: jax.Array        # [K] f32
    # These are compile-time FFI attributes, including when packed inside a jitted self-play scan.
    meta: tuple[int, int, int, int]

    def tree_flatten(self):
        return self[:-1], self.meta

    @classmethod
    def tree_unflatten(cls, meta, arrays):
        return cls(*arrays, meta)


class PackedKataTf(NamedTuple):
    # Keep ONLY JAX arrays in NamedTuple so it is a valid JAX pytree (31 buffers).
    stem_w: jax.Array          # [9 * stem_in, 192] bf16
    stem_b: jax.Array          # [192] f32
    attn_norm_sb: jax.Array    # [L, 2, 192] f32
    ffn_norm_sb: jax.Array     # [L, 2, 192] f32
    qk_norm_sb: jax.Array      # [L, 4, 32] f32 ([q_s, q_b, k_s, k_b])
    rope_freqs: jax.Array      # [L, 6, 16, 2] f32
    w_qkv: jax.Array           # [L, 3, 192, 192] int8
    s_qkv: jax.Array           # [L, 3, 192] f32
    w_out: jax.Array           # [L, 192, 192] int8
    s_out: jax.Array           # [L, 192] f32
    w_gu: jax.Array            # [L, 2*FFN, 192] paired 128-row [gate64 | up64] tiles, int8
    s_gu: jax.Array            # [L, 2*FFN] f32
    w_down: jax.Array          # [L, 192, FFN] int8
    s_down: jax.Array          # [L, 192] f32
    qkv_fp8_scales: jax.Array  # [L, 14] f32 ([q_sc, k_sc, v_sc[6], inv_v_sc[6]])
    final_norm_sb: jax.Array   # [2, 192] f32
    conv1pgv: jax.Array        # [192, 192] bf16: [conv1p(48); conv1g(48); conv1v(48); zeros(48)]
    head_norm_sb: jax.Array    # [6, 48] f32
    linear_g_w: jax.Array      # [96, 48] f32 (transposed for coalesced GPU loads!)
    pol_w: jax.Array           # [48] f32
    pol_b: jax.Array           # [1] f32
    q_w: jax.Array             # [K, 48] f32
    q_b: jax.Array             # [K] f32
    pass_pol_w: jax.Array      # [96] f32
    pass_pol_b: jax.Array      # [1] f32
    pass_q_w: jax.Array        # [96, K] f32 (transposed for coalesced GPU loads!)
    pass_q_b: jax.Array        # [K] f32
    val_l1_w: jax.Array        # [96, 128] f32 (transposed for coalesced GPU loads!)
    val_l1_b: jax.Array        # [128] f32
    val_out_w: jax.Array       # [128, K] f32 (transposed for coalesced GPU loads!)
    val_out_b: jax.Array       # [K] f32


def supports_kata_tf(model) -> bool:
    from ..network import AZKataTransformerBinnedNet

    if not isinstance(model, AZKataTransformerBinnedNet):
        return False
    if model.num_channels != KATA_TF_CH or model.dtype != jnp.bfloat16:
        return False
    if model.bins is None or model.bins.count > 16:
        return False
    stem_in = int(model.conv.kernel[...].shape[2])
    if not (1 <= stem_in <= 32):
        return False
    if not (3 <= model.height <= 11 and model.height == model.width):
        return False
    if len(model.blocks) == 0:
        return False
    for blk in model.blocks:
        if blk.use_bottleneck or len(blk.attns) != 1 or len(blk.ffns) != 1:
            return False
        attn = blk.attns[0]
        ffn = blk.ffns[0]
        if (
            attn.channels != KATA_TF_CH
            or attn.num_heads != KATA_TF_HEADS
            or attn.head_dim != KATA_TF_HEAD_DIM
            or not attn.qk_norm
        ):
            return False
        ffn_ch = int(ffn.w_down.kernel[...].shape[0])
        if (ffn_ch % 64) != 0 or ffn_ch > 768:
            return False
    return True


def _quant_row_s8(w: jax.Array) -> tuple[jax.Array, jax.Array]:
    w32 = jnp.asarray(w, dtype=jnp.float32)
    amax = jnp.max(jnp.abs(w32), axis=-1)
    scale = jnp.maximum(amax, 1e-6) / 127.0
    q = jnp.clip(jnp.round(w32 / scale[..., None]), -127.0, 127.0).astype(jnp.int8)
    return q, scale.astype(jnp.float32)


def _linear_nk(linear) -> jax.Array:
    return jnp.asarray(linear.kernel[...], dtype=jnp.float32).T


def _conv1x1_nk(conv) -> jax.Array:
    k = jnp.asarray(conv.kernel[...], dtype=jnp.float32)
    return k.reshape((k.shape[-2], k.shape[-1])).T


def pack_kata_tf(model, kernel: str = "int8") -> PackedKataTf:
    """Pack a flat AZKataTransformerBinnedNet into INT8 + FP8-FlashAttention GPU buffers."""
    if kernel != "int8":
        raise ValueError(f"pack_kata_tf only supports kernel='int8', got {kernel!r}")
    if not supports_kata_tf(model):
        raise ValueError("Model is not supported by the native KataTransformer INT8 kernel")

    stem_w = jnp.asarray(model.conv.kernel[...], dtype=jnp.float32).reshape((-1, KATA_TF_CH)).astype(jnp.bfloat16)
    stem_b = jnp.asarray(model.conv.bias[...], dtype=jnp.float32)

    attn_norm_list, ffn_norm_list, qk_norm_list, rope_list = [], [], [], []
    wqkv_list, sqkv_list, wo_list, so_list = [], [], [], []
    wgu_list, sgu_list, wd_list, sd_list = [], [], [], []
    fp8_sc_list = []

    for blk in model.blocks:
        attn = blk.attns[0]
        ffn = blk.ffns[0]

        ans = jnp.asarray(attn.norm.scale[...], dtype=jnp.float32)
        anb = jnp.asarray(attn.norm.bias[...], dtype=jnp.float32)
        attn_norm_list.append(jnp.stack([ans, anb], axis=0))

        fns = jnp.asarray(ffn.norm.scale[...], dtype=jnp.float32)
        fnb = jnp.asarray(ffn.norm.bias[...], dtype=jnp.float32)
        ffn_norm_list.append(jnp.stack([fns, fnb], axis=0))

        qns = jnp.asarray(attn.q_norm.scale[...], dtype=jnp.float32)
        qnb = jnp.asarray(attn.q_norm.bias[...], dtype=jnp.float32)
        kns = jnp.asarray(attn.k_norm.scale[...], dtype=jnp.float32)
        knb = jnp.asarray(attn.k_norm.bias[...], dtype=jnp.float32)
        qk_norm_list.append(jnp.stack([qns, qnb, kns, knb], axis=0))
        rope_list.append(jnp.asarray(attn.rope_freqs[...], dtype=jnp.float32))

        wq_f = _linear_nk(attn.q_proj)
        wk_f = _linear_nk(attn.k_proj)
        wv_f = _linear_nk(attn.v_proj)
        qkv_f = jnp.stack([wq_f, wk_f, wv_f], axis=0)  # [3, 192, 192]
        wqkv_q, sqkv_q = _quant_row_s8(qkv_f)
        wqkv_list.append(wqkv_q)
        sqkv_list.append(sqkv_q)

        wo_q, so_q = _quant_row_s8(_linear_nk(attn.out_proj))
        wo_list.append(wo_q)
        so_list.append(so_q)

        wg_f = _linear_nk(ffn.w_gate)  # [FFN, 192]
        wu_f = _linear_nk(ffn.w_up)    # [FFN, 192]
        ffn_ch = int(wg_f.shape[0])
        n_chunks = ffn_ch // 64
        gu_paired = jnp.concatenate(
            [wg_f.reshape((n_chunks, 64, KATA_TF_CH)), wu_f.reshape((n_chunks, 64, KATA_TF_CH))],
            axis=1,
        ).reshape((2 * ffn_ch, KATA_TF_CH))
        wgu_q, sgu_q = _quant_row_s8(gu_paired)
        wgu_list.append(wgu_q)
        sgu_list.append(sgu_q)

        wd_q, sd_q = _quant_row_s8(_linear_nk(ffn.w_down))
        wd_list.append(wd_q)
        sd_list.append(sd_q)

        # Analytical scale-invariant FP8 E4M3 scales with ~14-sigma headroom (< 448.0):
        # Q/K are unit-RMS * scale + bias; V is xn @ W_v^T where xn has RMS ~ rms(attn.norm.scale) + rms(bias).
        q_rms_est = jnp.sqrt(jnp.mean(qns * qns)) + jnp.max(jnp.abs(qnb))
        k_rms_est = jnp.sqrt(jnp.mean(kns * kns)) + jnp.max(jnp.abs(knb))
        q_sc = 32.0 / jnp.maximum(q_rms_est, 1.0)
        k_sc = 32.0 / jnp.maximum(k_rms_est, 1.0)

        x_rms_vec = jnp.sqrt(ans * ans + anb * anb)  # [192]
        wv_scaled = wv_f * x_rms_vec[None, :]        # [192, 192]
        wv_heads = wv_scaled.reshape((KATA_TF_HEADS, KATA_TF_HEAD_DIM, KATA_TF_CH))
        # Per-head RMS of V_h = sqrt(mean_d sum_c (W_v[h, d, c] * x_rms[c])^2)
        v_rms_h = jnp.sqrt(jnp.mean(jnp.sum(wv_heads * wv_heads, axis=-1), axis=-1))  # [6]
        v_sc_h = 32.0 / jnp.maximum(v_rms_h, 1e-4)
        inv_v_sc_h = 1.0 / v_sc_h
        fp8_sc_list.append(jnp.concatenate([jnp.stack([q_sc, k_sc]), v_sc_h, inv_v_sc_h], axis=0))

    pq = model.policy_q_head
    vh = model.value_head
    final_norm_sb = jnp.stack(
        [
            jnp.asarray(model.final_norm.scale[...], dtype=jnp.float32),
            jnp.asarray(model.final_norm.bias[...], dtype=jnp.float32),
        ],
        axis=0,
    )
    head_norm_sb = jnp.stack(
        [
            jnp.asarray(pq.norm_g.scale[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_g.bias[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_p.scale[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_p.bias[...], dtype=jnp.float32),
            jnp.asarray(vh.norm1.scale[...], dtype=jnp.float32),
            jnp.asarray(vh.norm1.bias[...], dtype=jnp.float32),
        ],
        axis=0,
    )
    atoms = int(model.bins.count)
    if pq.has_pass and pq.pass_policy is not None and pq.pass_q is not None:
        pass_pol_w = jnp.asarray(pq.pass_policy.kernel[...], dtype=jnp.float32)[:, 0]
        pass_pol_b = jnp.asarray(pq.pass_policy.bias[...], dtype=jnp.float32)
        # Keep [96, K] directly (nnx.Linear kernel is ALREADY [96, K] -> coalesced across k!)
        pass_q_w = jnp.asarray(pq.pass_q.kernel[...], dtype=jnp.float32)
        pass_q_b = jnp.asarray(pq.pass_q.bias[...], dtype=jnp.float32)
    else:
        pass_pol_w = jnp.zeros((96,), dtype=jnp.float32)
        pass_pol_b = jnp.zeros((1,), dtype=jnp.float32)
        pass_q_w = jnp.zeros((96, atoms), dtype=jnp.float32)
        pass_q_b = jnp.zeros((atoms,), dtype=jnp.float32)

    return PackedKataTf(
        stem_w=stem_w,
        stem_b=stem_b,
        attn_norm_sb=jnp.stack(attn_norm_list, axis=0),
        ffn_norm_sb=jnp.stack(ffn_norm_list, axis=0),
        qk_norm_sb=jnp.stack(qk_norm_list, axis=0),
        rope_freqs=jnp.stack(rope_list, axis=0),
        w_qkv=jnp.stack(wqkv_list, axis=0),
        s_qkv=jnp.stack(sqkv_list, axis=0),
        w_out=jnp.stack(wo_list, axis=0),
        s_out=jnp.stack(so_list, axis=0),
        w_gu=jnp.stack(wgu_list, axis=0),
        s_gu=jnp.stack(sgu_list, axis=0),
        w_down=jnp.stack(wd_list, axis=0),
        s_down=jnp.stack(sd_list, axis=0),
        qkv_fp8_scales=jnp.stack(fp8_sc_list, axis=0),
        final_norm_sb=final_norm_sb,
        conv1pgv=jnp.concatenate(
            [
                _conv1x1_nk(pq.conv1p),
                _conv1x1_nk(pq.conv1g),
                _conv1x1_nk(vh.conv1),
                jnp.zeros((48, KATA_TF_CH), dtype=jnp.float32),
            ],
            axis=0,
        ).astype(jnp.bfloat16),
        head_norm_sb=head_norm_sb,
        # Transposed head weights ([in, out] = raw nnx.Linear kernels!) for 100% coalesced GPU reads!
        linear_g_w=jnp.asarray(pq.linear_g.kernel[...], dtype=jnp.float32),  # [96, 48]
        pol_w=_conv1x1_nk(pq.policy_conv)[0],
        pol_b=jnp.asarray(pq.policy_conv.bias[...], dtype=jnp.float32),
        q_w=_conv1x1_nk(pq.q_conv),
        q_b=jnp.asarray(pq.q_conv.bias[...], dtype=jnp.float32),
        pass_pol_w=pass_pol_w,
        pass_pol_b=pass_pol_b,
        pass_q_w=pass_q_w,                                                   # [96, K]
        pass_q_b=pass_q_b,
        val_l1_w=jnp.asarray(vh.linear1.kernel[...], dtype=jnp.float32),     # [96, 128]
        val_l1_b=jnp.asarray(vh.linear1.bias[...], dtype=jnp.float32),
        val_out_w=jnp.asarray(vh.out.kernel[...], dtype=jnp.float32),        # [128, K]
        val_out_b=jnp.asarray(vh.out.bias[...], dtype=jnp.float32),
    )


def _scratch_specs(batch: int, cells: int) -> list[jax.ShapeDtypeStruct]:
    # Hex 3..8 (cells <= 64) is 100% SMEM-resident and needs zero L2 scratch!
    if cells <= 64:
        return [
            jax.ShapeDtypeStruct((1,), jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.int8),
            jax.ShapeDtypeStruct((1,), jnp.float32),
        ]
    from ._library import device_sm_count

    max_ctas = min(max(1, batch), device_sm_count() * 2)
    rows = max_ctas * cells
    return [
        jax.ShapeDtypeStruct((rows, KATA_TF_CH), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, KATA_TF_CH), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, KATA_TF_CH), jnp.int8),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
    ]


def apply_kata_tf(
    packed: PackedKataTf,
    observation: jax.Array,
    num_actions: int,
    atoms: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full KataTransformer INT8 forward pass returning (logits [B, A], vprobs [B, K], qprobs [B, A, K])."""
    from ._library import KATA_TF_NETWORK_TARGET, register_kata_tf_network

    register_kata_tf_network()
    batch, side = int(observation.shape[0]), int(observation.shape[1])
    cells = side * side
    results = [
        jax.ShapeDtypeStruct((batch, num_actions), jnp.float32),
        jax.ShapeDtypeStruct((batch, atoms), jnp.float32),
        jax.ShapeDtypeStruct((batch, num_actions, atoms), jnp.float32),
        *_scratch_specs(batch, cells),
    ]
    out = jax.ffi.ffi_call(KATA_TF_NETWORK_TARGET, results)(
        observation.astype(jnp.bool_),
        *packed,
    )
    return out[0], out[1], out[2]


def apply_kata_tf_compact(
    packed: PackedKataTf,
    obs_compact: jax.Array,
    d_boards: jax.Array,
    miss_keys: jax.Array,
    cache: PositionCache,
    num_actions: int,
    atoms: int,
    *,
    use_cache: bool = True,
) -> tuple[jax.Array, jax.Array, PositionCache]:
    """Compact dynamic-*d_boards KataTransformer INT8 forward pass with lock-free PositionCache writeback."""
    from ._library import KATA_TF_COMPACT_TARGET, register_kata_tf_compact

    register_kata_tf_compact()
    batch, side = int(obs_compact.shape[0]), int(obs_compact.shape[1])
    cells = side * side
    results = [
        jax.ShapeDtypeStruct((batch, atoms), jnp.float32),
        jax.ShapeDtypeStruct((batch, num_actions, atoms), jnp.float32),
        jax.ShapeDtypeStruct(cache.keys.shape, cache.keys.dtype),
        jax.ShapeDtypeStruct(cache.locks.shape, cache.locks.dtype),
        jax.ShapeDtypeStruct(cache.v.shape, cache.v.dtype),
        jax.ShapeDtypeStruct(cache.q.shape, cache.q.dtype),
        *_scratch_specs(batch, cells),
    ]
    # Args: 0=obs, 1=d_boards, 2=miss_keys, 3..33=*packed (31 buffers), 34..37=cache, 38=wave -> alias 34..37 to 2..5!
    aliases = {34: 2, 35: 3, 36: 4, 37: 5}
    call = jax.ffi.ffi_call(KATA_TF_COMPACT_TARGET, results, input_output_aliases=aliases)
    out = call(
        obs_compact.astype(jnp.bool_),
        d_boards.astype(jnp.int32),
        miss_keys,
        *packed,
        cache.keys,
        cache.locks,
        cache.v,
        cache.q,
        cache.wave,
        use_cache=np.int64(1 if use_cache else 0),
    )
    return out[0], out[1], PositionCache(keys=out[2], locks=out[3], v=out[4], q=out[5], wave=cache.wave)


def _quant_nvfp4_row_blk16(w_nk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantize [N, K] float32 weights into NVFP4 (e2m1x2 uint8 [N, K/2], ue4m3 sf [N, K/16], row outer f32 [N])."""
    w = jnp.asarray(w_nk, dtype=jnp.float32)
    n, k = w.shape
    assert k % 16 == 0
    row_max = jnp.maximum(jnp.max(jnp.abs(w), axis=-1), 1e-12)
    # Map row_max -> 6 * 448 so every block scale <= 448 and uses full normal ue4m3 range.
    w_outer = row_max / (6.0 * 448.0)  # [N]
    block = w.reshape((n, k // 16, 16))
    bmax = jnp.max(jnp.abs(block), axis=-1)
    sf_raw = jnp.clip(bmax / w_outer[:, None] / 6.0, 0.0, 448.0)
    sf_u8 = jax.lax.bitcast_convert_type(sf_raw.astype(jnp.float8_e4m3fn), jnp.uint8)

    # Decode the stored E4M3 bits. XLA can eliminate float32 -> float8 ->
    # float32 under fusion, which would quantize weights against a different
    # scale than the one consumed by the block-scaled MMA.
    exponent = (sf_u8 >> 3).astype(jnp.int32)
    mantissa = (sf_u8 & 7).astype(jnp.float32)
    sf = jnp.where(exponent == 0, mantissa / 512.0,
                   jnp.exp2((exponent - 7).astype(jnp.float32)) * (1.0 + mantissa / 8.0))
    scale = (sf * w_outer[:, None])[..., None]
    magnitude = jnp.abs(block)
    # Ties alternate between lower and upper codes for round-to-nearest-even.
    mag_code = (
        (magnitude > 0.25 * scale).astype(jnp.uint8)
        + (magnitude >= 0.75 * scale).astype(jnp.uint8)
        + (magnitude > 1.25 * scale).astype(jnp.uint8)
        + (magnitude >= 1.75 * scale).astype(jnp.uint8)
        + (magnitude > 2.50 * scale).astype(jnp.uint8)
        + (magnitude >= 3.50 * scale).astype(jnp.uint8)
        + (magnitude > 5.00 * scale).astype(jnp.uint8)
    )
    sign = (block < 0).astype(jnp.uint8) << 3
    nib = jnp.where(scale > 0, sign | mag_code, jnp.uint8(0)).reshape(n, k // 2, 2)
    packed = nib[..., 0] | (nib[..., 1] << jnp.uint8(4))
    return packed, sf_u8, w_outer.astype(jnp.float32)


def _quant_mxfp8_row_blk32(w_nk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantize [N, K] float32 weights into MXFP8 (e4m3 uint8 [N, K], ue8m0 sf [N, K/32], ones outer f32 [N])."""
    w = jnp.asarray(w_nk, dtype=jnp.float32)
    n, k = w.shape
    assert k % 32 == 0
    w_blk = w.reshape((n, k // 32, 32))
    bmax = jnp.maximum(jnp.max(jnp.abs(w_blk), axis=-1), 1e-30)
    # Ceil log2(bmax / 448.0) -> unbiased exponent e, stored as ue8m0 = e + 127
    exp_i = jnp.clip(jnp.ceil(jnp.log2(bmax / 448.0)).astype(jnp.int32) + 127, 1, 254)
    sf_u8 = exp_i.astype(jnp.uint8)
    sf_f32 = jnp.exp2((exp_i - 127).astype(jnp.float32))
    q_fp8 = jnp.clip(w_blk / sf_f32[..., None], -448.0, 448.0).astype(jnp.float8_e4m3fn)
    q_u8 = jax.lax.bitcast_convert_type(q_fp8, jnp.uint8).reshape((n, k))
    return q_u8, sf_u8, jnp.ones((n,), dtype=jnp.float32)


def pack_kata_tf_sm120(model, kernel: str = "nvfp4_ffn") -> PackedKataTfSm120:
    """Pack flat AZKataTransformerBinnedNet for the Blackwell SM 12.0a NVFP4/MXFP8 engine."""
    if kernel not in SM120_MODES:
        raise ValueError(f"pack_kata_tf_sm120 unknown kernel {kernel!r}; expected one of {sorted(SM120_MODES)}")
    if not supports_kata_tf(model) or len(model.blocks) > 16:
        raise ValueError("SM120 requires a supported flat KataTransformer with at most 16 blocks")

    attn_prec, ffn_prec, last_mxfp8 = SM120_MODES[kernel]
    num_layers = len(model.blocks)
    side = int(model.height)
    cells = side * side

    # Stem [3, 3, stem_in, 192] -> [192, stem_k_pad] bf16
    stem_raw = jnp.asarray(model.conv.kernel[...], dtype=jnp.float32)
    stem_in = int(stem_raw.shape[2])
    stem_k = 9 * stem_in
    stem_k_pad = (stem_k + 31) & ~31
    stem_nk = stem_raw.reshape((stem_k, KATA_TF_CH)).T  # [192, stem_k]
    if stem_k_pad > stem_k:
        stem_nk = jnp.pad(stem_nk, ((0, 0), (0, stem_k_pad - stem_k)))
    stem_w = stem_nk.astype(jnp.bfloat16)
    stem_b = jnp.asarray(model.conv.bias[...], dtype=jnp.float32)

    # Precomputed 2D RoPE coordinates (exact match to AZKataTransformerBinnedNet)
    idx = jnp.arange(cells, dtype=jnp.int32)
    s_y = (idx // side).astype(jnp.float32) - 0.5 * (side - 1)
    s_x = (idx % side).astype(jnp.float32) - 0.5 * (side - 1)

    attn_norm_list, ffn_norm_list, qk_norm_list, rope_cs_list = [], [], [], []
    wqkv_d_list, wqkv_s_list, wqkv_o_list = [], [], []
    wo_d_list, wo_s_list, wo_o_list = [], [], []
    wgu_d_list, wgu_s_list, wgu_o_list = [], [], []
    wd_d_list, wd_s_list, wd_o_list = [], [], []
    fp8_sc_list = []

    for li, blk in enumerate(model.blocks):
        attn = blk.attns[0]
        ffn = blk.ffns[0]
        a_is_mxfp8 = (attn_prec == 1) or (last_mxfp8 == 1 and li == num_layers - 1)
        f_is_mxfp8 = (ffn_prec == 1) or (last_mxfp8 == 1 and li == num_layers - 1)
        qa_fn = _quant_mxfp8_row_blk32 if a_is_mxfp8 else _quant_nvfp4_row_blk16
        qf_fn = _quant_mxfp8_row_blk32 if f_is_mxfp8 else _quant_nvfp4_row_blk16

        ans = jnp.asarray(attn.norm.scale[...], dtype=jnp.float32)
        anb = jnp.asarray(attn.norm.bias[...], dtype=jnp.float32)
        attn_norm_list.append(jnp.stack([ans, anb], axis=0))

        fns = jnp.asarray(ffn.norm.scale[...], dtype=jnp.float32)
        fnb = jnp.asarray(ffn.norm.bias[...], dtype=jnp.float32)
        ffn_norm_list.append(jnp.stack([fns, fnb], axis=0))

        qns = jnp.asarray(attn.q_norm.scale[...], dtype=jnp.float32)
        qnb = jnp.asarray(attn.q_norm.bias[...], dtype=jnp.float32)
        kns = jnp.asarray(attn.k_norm.scale[...], dtype=jnp.float32)
        knb = jnp.asarray(attn.k_norm.bias[...], dtype=jnp.float32)
        qk_norm_list.append(jnp.stack([qns, qnb, kns, knb], axis=0))

        # Precompute (cos, sin) [6, cells, 16, 2]
        freqs = jnp.asarray(attn.rope_freqs[...], dtype=jnp.float32)  # [6, 16, 2]
        ang = s_x[None, :, None] * freqs[:, None, :, 0] + s_y[None, :, None] * freqs[:, None, :, 1]
        rope_cs_list.append(jnp.stack([jnp.cos(ang), jnp.sin(ang)], axis=-1).astype(jnp.float32))

        wq_f = _linear_nk(attn.q_proj)
        wk_f = _linear_nk(attn.k_proj)
        wv_f = _linear_nk(attn.v_proj)
        qkv_f = jnp.concatenate([wq_f, wk_f, wv_f], axis=0)  # [3*192, 192]
        qd, qs, qo = qa_fn(qkv_f)
        wqkv_d_list.append(qd.reshape((-1,)))
        wqkv_s_list.append(qs.reshape((-1,)))
        wqkv_o_list.append(qo.reshape((3, KATA_TF_CH)))

        od, os_, oo = qa_fn(_linear_nk(attn.out_proj))
        wo_d_list.append(od.reshape((-1,)))
        wo_s_list.append(os_.reshape((-1,)))
        wo_o_list.append(oo)

        wg_f = _linear_nk(ffn.w_gate)
        wu_f = _linear_nk(ffn.w_up)
        ffn_ch = int(wg_f.shape[0])
        n_chunks = ffn_ch // 64
        gu_paired = jnp.concatenate(
            [wg_f.reshape((n_chunks, 64, KATA_TF_CH)), wu_f.reshape((n_chunks, 64, KATA_TF_CH))],
            axis=1,
        ).reshape((2 * ffn_ch, KATA_TF_CH))
        gd, gs, go = qf_fn(gu_paired)
        wgu_d_list.append(gd.reshape((-1,)))
        wgu_s_list.append(gs.reshape((-1,)))
        wgu_o_list.append(go)

        dd, ds, do = qf_fn(_linear_nk(ffn.w_down))
        wd_d_list.append(dd.reshape((-1,)))
        wd_s_list.append(ds.reshape((-1,)))
        wd_o_list.append(do)

        # Analytical FP8 QKV scales (same formula as INT8 kernel)
        q_rms_est = jnp.sqrt(jnp.mean(qns * qns)) + jnp.max(jnp.abs(qnb))
        k_rms_est = jnp.sqrt(jnp.mean(kns * kns)) + jnp.max(jnp.abs(knb))
        q_sc = 32.0 / jnp.maximum(q_rms_est, 1.0)
        k_sc = 32.0 / jnp.maximum(k_rms_est, 1.0)
        x_rms_vec = jnp.sqrt(ans * ans + anb * anb)
        wv_heads = (wv_f * x_rms_vec[None, :]).reshape((KATA_TF_HEADS, KATA_TF_HEAD_DIM, KATA_TF_CH))
        v_rms_h = jnp.sqrt(jnp.mean(jnp.sum(wv_heads * wv_heads, axis=-1), axis=-1))
        v_sc_h = 32.0 / jnp.maximum(v_rms_h, 1e-4)
        fp8_sc_list.append(jnp.concatenate([jnp.stack([q_sc, k_sc]), v_sc_h, 1.0 / v_sc_h], axis=0))

    pq = model.policy_q_head
    vh = model.value_head
    final_norm_sb = jnp.stack(
        [
            jnp.asarray(model.final_norm.scale[...], dtype=jnp.float32),
            jnp.asarray(model.final_norm.bias[...], dtype=jnp.float32),
        ],
        axis=0,
    )
    head_norm_sb = jnp.stack(
        [
            jnp.asarray(pq.norm_g.scale[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_g.bias[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_p.scale[...], dtype=jnp.float32),
            jnp.asarray(pq.norm_p.bias[...], dtype=jnp.float32),
            jnp.asarray(vh.norm1.scale[...], dtype=jnp.float32),
            jnp.asarray(vh.norm1.bias[...], dtype=jnp.float32),
        ],
        axis=0,
    )
    atoms = int(model.bins.count)
    if pq.has_pass and pq.pass_policy is not None and pq.pass_q is not None:
        pass_pol_w = jnp.asarray(pq.pass_policy.kernel[...], dtype=jnp.float32)[:, 0]
        pass_pol_b = jnp.asarray(pq.pass_policy.bias[...], dtype=jnp.float32)
        pass_q_w = jnp.asarray(pq.pass_q.kernel[...], dtype=jnp.float32)
        pass_q_b = jnp.asarray(pq.pass_q.bias[...], dtype=jnp.float32)
    else:
        pass_pol_w = jnp.zeros((96,), dtype=jnp.float32)
        pass_pol_b = jnp.zeros((1,), dtype=jnp.float32)
        pass_q_w = jnp.zeros((96, atoms), dtype=jnp.float32)
        pass_q_b = jnp.zeros((atoms,), dtype=jnp.float32)

    return PackedKataTfSm120(
        stem_w=stem_w,
        stem_b=stem_b,
        attn_norm_sb=jnp.stack(attn_norm_list, axis=0),
        ffn_norm_sb=jnp.stack(ffn_norm_list, axis=0),
        qk_norm_sb=jnp.stack(qk_norm_list, axis=0),
        rope_cs=jnp.stack(rope_cs_list, axis=0),
        w_qkv_data=jnp.concatenate(wqkv_d_list, axis=0),
        w_qkv_sf=jnp.concatenate(wqkv_s_list, axis=0),
        w_qkv_outer=jnp.stack(wqkv_o_list, axis=0),
        w_out_data=jnp.concatenate(wo_d_list, axis=0),
        w_out_sf=jnp.concatenate(wo_s_list, axis=0),
        w_out_outer=jnp.stack(wo_o_list, axis=0),
        w_gu_data=jnp.concatenate(wgu_d_list, axis=0),
        w_gu_sf=jnp.concatenate(wgu_s_list, axis=0),
        w_gu_outer=jnp.stack(wgu_o_list, axis=0),
        w_down_data=jnp.concatenate(wd_d_list, axis=0),
        w_down_sf=jnp.concatenate(wd_s_list, axis=0),
        w_down_outer=jnp.stack(wd_o_list, axis=0),
        qkv_fp8_scales=jnp.stack(fp8_sc_list, axis=0),
        final_norm_sb=final_norm_sb,
        conv1pgv=jnp.concatenate(
            [
                _conv1x1_nk(pq.conv1p),
                _conv1x1_nk(pq.conv1g),
                _conv1x1_nk(vh.conv1),
                jnp.zeros((48, KATA_TF_CH), dtype=jnp.float32),
            ],
            axis=0,
        ).astype(jnp.bfloat16),
        head_norm_sb=head_norm_sb,
        linear_g_w=jnp.asarray(pq.linear_g.kernel[...], dtype=jnp.float32),
        pol_w=_conv1x1_nk(pq.policy_conv)[0],
        pol_b=jnp.asarray(pq.policy_conv.bias[...], dtype=jnp.float32),
        q_w=_conv1x1_nk(pq.q_conv),
        q_b=jnp.asarray(pq.q_conv.bias[...], dtype=jnp.float32),
        pass_pol_w=pass_pol_w,
        pass_pol_b=pass_pol_b,
        pass_q_w=pass_q_w,
        pass_q_b=pass_q_b,
        val_l1_w=jnp.asarray(vh.linear1.kernel[...], dtype=jnp.float32),
        val_l1_b=jnp.asarray(vh.linear1.bias[...], dtype=jnp.float32),
        val_out_w=jnp.asarray(vh.out.kernel[...], dtype=jnp.float32),
        val_out_b=jnp.asarray(vh.out.bias[...], dtype=jnp.float32),
        meta=(attn_prec, ffn_prec, last_mxfp8, stem_in),
    )


def _scratch_specs_sm120(batch: int, cells: int) -> list[jax.ShapeDtypeStruct]:
    chunk_b = min(max(1, batch), KATA_TF_SM120_BCHUNK)
    m_chunk = chunk_b * cells
    s_pad32 = (cells + 31) & ~31
    qkv_bytes = max(3 * chunk_b * KATA_TF_HEADS * s_pad32 * KATA_TF_HEAD_DIM, m_chunk * 144 * 2)
    return [
        jax.ShapeDtypeStruct((m_chunk, KATA_TF_CH), jnp.bfloat16),
        jax.ShapeDtypeStruct((m_chunk, KATA_TF_CH), jnp.uint8),
        jax.ShapeDtypeStruct((m_chunk, 12), jnp.uint8),
        jax.ShapeDtypeStruct((qkv_bytes,), jnp.uint8),
    ]


def apply_kata_tf_sm120(
    packed: PackedKataTfSm120,
    observation: jax.Array,
    num_actions: int,
    atoms: int,
    *,
    meta_static: tuple[int, int, int, int] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full Blackwell SM 12.0a NVFP4/MXFP8 forward pass."""
    from ._library import KATA_TF_SM120_NETWORK_TARGET, register_kata_tf_sm120_network

    register_kata_tf_sm120_network()
    if meta_static is not None and meta_static != packed.meta:
        raise ValueError("SM120 FFI attributes must match the packed weights")
    attn_prec, ffn_prec, last_mxfp8, stem_in = packed.meta

    batch, side = int(observation.shape[0]), int(observation.shape[1])
    cells = side * side
    results = [
        jax.ShapeDtypeStruct((batch, num_actions), jnp.float32),
        jax.ShapeDtypeStruct((batch, atoms), jnp.float32),
        jax.ShapeDtypeStruct((batch, num_actions, atoms), jnp.float32),
        *_scratch_specs_sm120(batch, cells),
    ]
    out = jax.ffi.ffi_call(KATA_TF_SM120_NETWORK_TARGET, results)(
        observation.astype(jnp.bool_),
        *packed[:-1],
        attn_prec=np.int64(attn_prec),
        ffn_prec=np.int64(ffn_prec),
        last_mxfp8=np.int64(last_mxfp8),
        stem_in=np.int64(stem_in),
    )
    return out[0], out[1], out[2]


def apply_kata_tf_sm120_compact(
    packed: PackedKataTfSm120,
    obs_compact: jax.Array,
    d_boards: jax.Array,
    miss_keys: jax.Array,
    cache: PositionCache,
    num_actions: int,
    atoms: int,
    *,
    use_cache: bool = True,
    meta_static: tuple[int, int, int, int] | None = None,
) -> tuple[jax.Array, jax.Array, PositionCache]:
    """Compact dynamic-*d_boards SM 12.0a NVFP4/MXFP8 forward pass with PositionCache writeback."""
    from ._library import KATA_TF_SM120_COMPACT_TARGET, register_kata_tf_sm120_compact

    register_kata_tf_sm120_compact()
    if meta_static is not None and meta_static != packed.meta:
        raise ValueError("SM120 FFI attributes must match the packed weights")
    attn_prec, ffn_prec, last_mxfp8, stem_in = packed.meta

    batch, side = int(obs_compact.shape[0]), int(obs_compact.shape[1])
    if d_boards.size != 1:
        raise ValueError("SM120 compact inference expects one active-board count")
    if use_cache:
        if miss_keys.shape != (batch, 10) or miss_keys.dtype != jnp.uint32:
            raise ValueError("SM120 expects one ten-word position key per board")
        expected = ((CACHE_SLOTS, 10), (CACHE_SLOTS,), (CACHE_SLOTS, atoms),
                    (CACHE_SLOTS, num_actions, atoms), (1,))
        dtypes = (jnp.uint32, jnp.uint32, jnp.bfloat16, jnp.bfloat16, jnp.uint32)
        if any(x.shape != shape or x.dtype != dtype for x, shape, dtype in zip(cache, expected, dtypes)):
            raise ValueError("SM120 needs an enabled position cache matching the number of actions and bins")
    cells = side * side
    results = [
        jax.ShapeDtypeStruct((batch, atoms), jnp.float32),
        jax.ShapeDtypeStruct((batch, num_actions, atoms), jnp.float32),
        jax.ShapeDtypeStruct(cache.keys.shape, cache.keys.dtype),
        jax.ShapeDtypeStruct(cache.locks.shape, cache.locks.dtype),
        jax.ShapeDtypeStruct(cache.v.shape, cache.v.dtype),
        jax.ShapeDtypeStruct(cache.q.shape, cache.q.dtype),
        *_scratch_specs_sm120(batch, cells),
    ]
    # Args: 0=obs, 1=d_boards, 2=miss_keys, 3..37=*packed[:-1] (35 buffers), 38..41=cache, 42=wave -> alias 38..41 to 2..5!
    cache_start = 3 + len(packed[:-1])
    aliases = {cache_start + i: 2 + i for i in range(4)}
    call = jax.ffi.ffi_call(KATA_TF_SM120_COMPACT_TARGET, results, input_output_aliases=aliases)
    out = call(
        obs_compact.astype(jnp.bool_),
        d_boards.astype(jnp.int32),
        miss_keys,
        *packed[:-1],
        cache.keys,
        cache.locks,
        cache.v,
        cache.q,
        cache.wave,
        use_cache=np.int64(1 if use_cache else 0),
        attn_prec=np.int64(attn_prec),
        ffn_prec=np.int64(ffn_prec),
        last_mxfp8=np.int64(last_mxfp8),
        stem_in=np.int64(stem_in),
    )
    return out[0], out[1], PositionCache(keys=out[2], locks=out[3], v=out[4], q=out[5], wave=cache.wave)


def make_kata_tf_evaluator(model, kernel: str = "int8"):
    """`play_search.make_evaluator` for flat `AZKataTransformerBinnedNet` (INT8 or SM 12.0a NVFP4/MXFP8)."""
    from .. import binned
    from ..play_search import EvaluatorOutput

    support = jnp.asarray(binned.support(model.bins))
    num_actions = int(model.num_actions)
    atoms = int(model.bins.count)

    if kernel in SM120_MODES:
        packed = pack_kata_tf_sm120(model, kernel)
        apply = apply_kata_tf_sm120
    else:
        packed = pack_kata_tf(model, kernel)
        apply = apply_kata_tf

    def evaluator(observation):
        logits, value_probs, action_probs = apply(packed, observation, num_actions, atoms)
        return EvaluatorOutput(
            logits=logits,
            value=2.0 * binned.mean(value_probs, support) - 1.0,
            alpha_v=value_probs,
            alpha_q=action_probs,
            support=support,
        )

    evaluator.packed = packed  # type: ignore[attr-defined]
    evaluator.kernel = kernel  # type: ignore[attr-defined]
    evaluator.support = support  # type: ignore[attr-defined]
    return evaluator
