"""Tests for the SMEM-resident INT8 + FP8-FlashAttention flat AZKataTransformerBinnedNet megakernel."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi import binned
from scacchi.envs import make_env
from scacchi.native_binned._library import find_nvcc
from scacchi.native_binned.kata_tf import (
    _quant_nvfp4_row_blk16,
    apply_kata_tf,
    apply_kata_tf_compact,
    apply_kata_tf_sm120,
    apply_kata_tf_sm120_compact,
    make_kata_tf_evaluator,
    pack_kata_tf,
    pack_kata_tf_sm120,
    supports_kata_tf,
)
from scacchi.native_binned.network import CACHE_SLOTS, empty_position_cache
from scacchi.native_binned.search import empty_fast_tree_carry, fused_fast_search
from scacchi.network import AZBinnedNet, AZKataTransformerBinnedNet
from scacchi.play_search import make_search_player
from scacchi.types import (
    ActionCommitmentConfig,
    BinConfig,
    BinnedThompsonSearchConfig,
    SearchConfig,
    SearchKind,
)


def _kernel_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        find_nvcc()
    except RuntimeError:
        return False
    return True


needs_kernel = pytest.mark.skipif(not _kernel_available(), reason="needs a CUDA GPU and nvcc")


def _make_kata_tf(side: int, *, num_blocks: int = 4, ffn: int = 512, seed: int = 0):
    env = make_env("hex", side)
    model = AZKataTransformerBinnedNet(
        env.num_actions,
        env.observation_shape,
        num_channels=192,
        num_blocks=num_blocks,
        ffn_channels=ffn,
        num_heads=6,
        inner_blocks=1,
        qk_norm=True,
        bins=BinConfig(count=9),
        dtype=jnp.bfloat16,
        canonicalize_hex_color=True,
        rngs=nnx.Rngs(seed),
    )
    k = jax.random.PRNGKey(seed + 101)
    model.policy_q_head.policy_conv.kernel[...] = (
        jax.random.normal(k, model.policy_q_head.policy_conv.kernel[...].shape) * 0.2
    )
    model.policy_q_head.q_conv.kernel[...] = (
        jax.random.normal(jax.random.fold_in(k, 1), model.policy_q_head.q_conv.kernel[...].shape) * 0.2
    )
    model.value_head.out.kernel[...] = (
        jax.random.normal(jax.random.fold_in(k, 2), model.value_head.out.kernel[...].shape) * 0.2
    )
    return env, model


def _random_obs(batch: int, side: int, seed: int = 42) -> jax.Array:
    rng = np.random.default_rng(seed)
    m = rng.integers(0, 3, size=(batch, side, side))
    obs = np.zeros((batch, side, side, 4), dtype=np.uint8)
    obs[:, :, :, 0] = m == 1
    obs[:, :, :, 1] = m == 2
    obs[:, :, :, 2] = (np.arange(batch) % 2)[:, None, None]
    return jnp.asarray(obs, dtype=jnp.bool_)


@needs_kernel
@pytest.mark.parametrize("side", [5, 8, 10])
def test_kata_tf_int8_matches_jax(side: int):
    env, model = _make_kata_tf(side, seed=side)
    assert supports_kata_tf(model)
    obs = _random_obs(32, side, seed=side + 7)
    ref = model(obs, train=False)

    packed = pack_kata_tf(model, "int8")
    logits, vprobs, qprobs = apply_kata_tf(packed, obs, env.num_actions, 9)

    assert float(jnp.max(jnp.abs(logits - ref.logits))) < 0.10
    assert float(jnp.max(jnp.abs(vprobs - ref.value_probs))) < 0.03
    assert float(jnp.max(jnp.abs(qprobs - ref.action_probs))) < 0.03
    assert np.allclose(np.asarray(jnp.sum(vprobs, axis=-1)), 1.0, atol=1e-5)
    assert np.allclose(np.asarray(jnp.sum(qprobs, axis=-1)), 1.0, atol=1e-5)


@needs_kernel
@pytest.mark.parametrize("side", [8, 10])
def test_kata_tf_compact_and_fast_search(side: int):
    env, model = _make_kata_tf(side, seed=side + 3)
    packed = pack_kata_tf(model, "int8")
    obs = _random_obs(32, side, seed=99)
    _, full_v, full_q = apply_kata_tf(packed, obs, env.num_actions, 9)

    cache = empty_position_cache(env.num_actions, 9, enabled=True)
    assert cache.keys.shape[0] == CACHE_SLOTS == 524288
    d_active = jnp.asarray([13], dtype=jnp.int32)
    miss_keys = jnp.zeros((32, 10), dtype=jnp.uint32)
    comp_v, comp_q, cache = apply_kata_tf_compact(
        packed, obs, d_active, miss_keys, cache, env.num_actions, 9, use_cache=True
    )
    assert np.allclose(np.asarray(comp_v[:13]), np.asarray(full_v[:13]), atol=1e-5)
    assert np.allclose(np.asarray(comp_q[:13]), np.asarray(full_q[:13]), atol=1e-5)

    pts = jnp.asarray(binned.support(model.bins), dtype=jnp.float32)
    batch = 32
    keys = jax.random.split(jax.random.PRNGKey(11), batch)
    state = jax.vmap(env.init)(keys)
    tc = empty_fast_tree_carry(batch, 12, env.num_actions, 9, side * side)
    summary, policy, action, tc, cache = fused_fast_search(
        packed,
        state,
        jax.random.PRNGKey(12),
        points=pts,
        num_simulations=12,
        tree_carry=tc,
        cache=cache,
        subtree_reuse=True,
        use_cache=True,
        early_stop_prob=0.96,
        early_stop_evpi=0.005,
        min_stop_nodes=6,
    )
    assert bool(jnp.all(jnp.isfinite(policy)))
    assert bool(jnp.all(jnp.isfinite(summary.value_alpha)))
    filled0 = int(jnp.sum(cache.locks >= 2))
    assert filled0 > 0

    state2 = jax.vmap(env.step)(state, action)
    tc = tc._replace(prev_actions=action, was_reset=state2.terminated)
    summary2, policy2, _, _, cache = fused_fast_search(
        packed,
        state2,
        jax.random.PRNGKey(13),
        points=pts,
        num_simulations=12,
        tree_carry=tc,
        cache=cache,
        subtree_reuse=True,
        use_cache=True,
        early_stop_prob=0.96,
        early_stop_evpi=0.005,
        min_stop_nodes=6,
    )
    assert bool(jnp.all(jnp.isfinite(policy2)))
    assert bool(jnp.all(jnp.isfinite(summary2.value_alpha)))
    assert int(jnp.sum(cache.locks >= 2)) >= filled0

    player = make_search_player(
        env,
        model,
        SearchConfig(
            kind=SearchKind.binned_thompson,
            binned_thompson=BinnedThompsonSearchConfig(
                num_simulations=8,
                network_kernel="int8",
                search_kernel="fused",
                fast_search=True,
                position_cache=True,
                early_stop_evpi=0.005,
            ),
        ),
        ActionCommitmentConfig(),
    )
    pout = player(state, jax.random.PRNGKey(14))
    assert pout.action.shape == (batch,)
    assert pout.posterior is not None and bool(jnp.all(jnp.isfinite(pout.posterior.prediction.policy)))


@needs_kernel
@pytest.mark.parametrize("side", [8, 10])
def test_kata_tf_large_batch_determinism_and_no_nan(side: int):
    env, model = _make_kata_tf(side, seed=side + 5)
    packed = pack_kata_tf(model, "int8")
    obs = _random_obs(2048, side, seed=123)
    fn = jax.jit(lambda x: apply_kata_tf(packed, x, env.num_actions, 9))
    ref_l, ref_v, ref_q = fn(obs)
    jax.block_until_ready((ref_l, ref_v, ref_q))
    assert bool(jnp.all(jnp.isfinite(ref_l)))
    assert bool(jnp.all(jnp.isfinite(ref_v)))
    assert bool(jnp.all(jnp.isfinite(ref_q)))
    for _ in range(4):
        l, v, q = fn(obs)
        jax.block_until_ready((l, v, q))
        np.testing.assert_array_equal(np.asarray(l), np.asarray(ref_l))
        np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))
        np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))

@pytest.mark.skipif(
    not _kernel_available() or getattr(jax.devices()[0], "compute_capability", None) != "12.0",
    reason="requires SM 12.0 and nvcc",
)
@pytest.mark.parametrize("side,mode", [(5, "mxfp8"), (10, "nvfp4_ffn_l3"), (9, "nvfp4_rtn")])
def test_sm120_full_and_compact_share_packed_layout(side, mode):
    env, model = _make_kata_tf(side, num_blocks=2, seed=11)
    packed = pack_kata_tf_sm120(model, mode)
    obs = _random_obs(19, side)
    run = jax.jit(lambda weights, x: apply_kata_tf_sm120(weights, x, env.num_actions, 9))
    logits, v, q = run(packed, obs)
    repeated = run(packed, obs)
    for a, b in zip((logits, v, q), repeated, strict=True):
        np.testing.assert_array_equal(a, b)
    if mode == "nvfp4_ffn_l3":
        # Precision changes inside the projection kernel. A CTA must never
        # overwrite a neighbor's input, including across a partial final chunk.
        ids = (jnp.arange(1057) * 11) % len(obs)
        for actual, expected in zip(run(packed, obs[ids]), (logits, v, q), strict=True):
            np.testing.assert_array_equal(actual, expected[ids])
    ref = model(obs, train=False)
    # Compare probability mass moved across whole distributions. Individual
    # categorical bins can differ markedly under four-bit post-training quantization.
    for probs, target in [(v, ref.value_probs), (q, ref.action_probs)]:
        total_variation = 0.5 * jnp.abs(probs - target).sum(axis=-1)
        bound = 0.13 if mode == "nvfp4_rtn" else 0.055
        assert float(total_variation.mean()) < bound
    np.testing.assert_allclose(jnp.sum(q, axis=-1), 1.0, atol=1e-5)

    use_cache = side == 5
    cache = empty_position_cache(env.num_actions, 9, enabled=use_cache)
    keys = jnp.zeros((len(obs), 10), jnp.uint32).at[0, 8].set(jnp.uint32(1 << 31))
    compact = jax.jit(lambda w, x, d, c: apply_kata_tf_sm120_compact(
        w, x, d, keys, c, env.num_actions, 9, use_cache=use_cache,
    ))
    vc, qc, updated = compact(packed, obs, jnp.array([13], jnp.int32), cache)
    if use_cache:
        slots = np.flatnonzero(np.asarray(updated.locks))
        assert len(slots) == 1
        np.testing.assert_array_equal(updated.keys[slots[0]], keys[0])
        np.testing.assert_array_equal(updated.q[slots[0]], q[0].astype(jnp.bfloat16))
        np.testing.assert_array_equal(updated.v[slots[0]], v[0].astype(jnp.bfloat16))
    np.testing.assert_allclose(vc[:13], v[:13], atol=1e-5)
    np.testing.assert_allclose(qc[:13], q[:13], atol=1e-5)

def test_fp4_weights_use_stored_scale_and_ties_to_even():
    import ml_dtypes

    rng = np.random.default_rng(17)
    w = rng.normal(size=(24, 64)).astype(np.float32)
    midpoints = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], np.float32)
    w[0] = np.tile(np.concatenate([midpoints, -midpoints]), 4)
    w[1] = 0
    outer = np.maximum(np.abs(w).max(-1), 1e-12) / (6 * 448)
    blocks = w.reshape(24, 4, 16)
    sf = (np.abs(blocks).max(-1) / outer[:, None] / 6).clip(0, 448).astype(ml_dtypes.float8_e4m3fn)
    scale = (sf.astype(np.float32) * outer[:, None])[..., None]
    codes = np.divide(blocks, scale, where=scale != 0, out=np.zeros_like(blocks))
    codes = codes.clip(-6, 6).astype(ml_dtypes.float4_e2m1fn).view(np.uint8).reshape(24, 32, 2)
    expected = codes[..., 0] | (codes[..., 1] << 4)
    for fn in (_quant_nvfp4_row_blk16, jax.jit(_quant_nvfp4_row_blk16)):
        packed, stored, actual_outer = fn(jnp.asarray(w))
        np.testing.assert_array_equal(packed, expected)
        np.testing.assert_array_equal(stored, sf.view(np.uint8))
        np.testing.assert_allclose(actual_outer, outer, rtol=1e-7)

def test_sm120_search_rejects_resnet():
    env = make_env("hex", 5)
    model = AZBinnedNet(env.num_actions, env.observation_shape, num_channels=128,
                        num_blocks=6, dtype=jnp.bfloat16, bins=BinConfig(count=9), rngs=nnx.Rngs(0))
    cfg = SearchConfig(kind=SearchKind.binned_thompson,
                       binned_thompson=BinnedThompsonSearchConfig(network_kernel="nvfp4_rtn"))
    with pytest.raises(ValueError, match="nvfp4_rtn requires a supported flat AZKataTransformerBinnedNet"):
        make_search_player(env, model, cfg, ActionCommitmentConfig())


@pytest.fixture(scope="module")
def qkv_probe(tmp_path_factory):
    import ctypes
    from pathlib import Path
    import subprocess

    path = tmp_path_factory.mktemp("qkv_probe") / "qkv.so"
    source = Path(__file__).with_name("qkv_fixture.cu")
    includes = source.parents[1] / "scacchi" / "native_binned"
    subprocess.run([str(find_nvcc()), "-O3", "-std=c++17", "-gencode=arch=compute_120a,code=sm_120a", "--shared",
                    "-Xcompiler", "-fPIC", "-I", str(includes), str(source), "-o", str(path)], check=True)
    fn = ctypes.CDLL(str(path)).run_qkv
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


@pytest.mark.skipif(
    not _kernel_available() or getattr(jax.devices()[0], "compute_capability", None) != "12.0",
    reason="requires SM 12.0 and nvcc",
)
@pytest.mark.parametrize("side,fp4,mixed", [(9, True, False), (5, True, True), (10, True, False), (8, False, True)])
def test_sm120_qkv_bytes_and_inactive_rows(qkv_probe, side, fp4, mixed):
    import ml_dtypes

    # Zero Q/K projections make the learned Q/K norm biases a known vector.
    # Quarter-turn RoPE varies by cell, pair and head. V reads signed column 0.
    boards, live, cells = 5, 3, side * side
    padded = (cells + 31) // 32 * 32
    x = np.zeros((boards * cells, 96 if fp4 and not mixed else 192), np.uint8)
    sign = np.where(np.arange(boards * cells) % 2, -1, 1)
    x[:, 0] = np.where(sign < 0, 10 if fp4 else 0xb8, 2 if fp4 else 0x38)
    scale = 0x38 if fp4 else 0x7f
    xs = np.full((boards * cells, 12 if fp4 or mixed else 6), scale, np.uint8)
    weights = np.zeros((576, 96 if fp4 else 192), np.uint8)
    values = np.tile([0.5, 1, -1.5, 2, -3, 4], 32).astype(np.float32)
    dtype = ml_dtypes.float4_e2m1fn if fp4 else ml_dtypes.float8_e4m3fn
    weights[384:, 0] = values.astype(dtype).view(np.uint8)
    ws = np.full((576, 12 if fp4 else 6), scale, np.uint8)
    outer = np.full(576, 8, np.float32)
    norm = np.zeros((4, 32), np.float32)
    norm[1] = (np.arange(32) % 13) + 1
    norm[3] = np.roll(norm[1], 5)
    h, c, d = np.indices((6, cells, 16))
    phase = (h + c + d) % 4
    cs = np.stack((np.choose(phase, [1, 0, -1, 0]), np.choose(phase, [0, 1, 0, -1])), -1).astype(np.float32)

    result = np.full((3, boards, 6, padded, 32), 0xa5, np.uint8)
    expected = result.copy()
    for plane, bias in enumerate((norm[1], norm[3])):
        a, b = np.split(bias, 2)
        lo = a * cs[..., 0] - b * cs[..., 1]
        hi = b * cs[..., 0] + a * cs[..., 1]
        expected[plane, :live, :, :cells] = np.concatenate((lo, hi), -1).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    v = sign.reshape(boards, 1, cells, 1) * values.reshape(1, 6, 1, 32)
    expected[2, :live, :, :cells] = v[:live].astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    args = [np.array([live], np.int32), x, xs, weights, ws, outer, norm, cs, np.ones(14, np.float32)]
    buffers = jax.block_until_ready(tuple(jax.device_put(t) for t in args))
    pointers = np.array([t.unsafe_buffer_pointer() for t in buffers], dtype=np.uintp)
    assert qkv_probe(boards, side, fp4, mixed, pointers.ctypes.data, result.ctypes.data) == 0
    np.testing.assert_array_equal(result, expected)
