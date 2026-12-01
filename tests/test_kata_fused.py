"""Fused signed-INT8 training kernels of the flat KataTransformer (scacchi/native_binned/kata_fused.*).

Each sublayer is checked against a float32 model of the same sublayer: the forward value, and the
gradients through the custom VJP, whose stochastic rounding must average to the float gradient. Token
counts that are not a multiple of the 128-token tile, zero rows and cotangents spanning four orders
of magnitude exercise the tails, the scale guards and the two-digit weight-gradient operands.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

requires_sm120 = pytest.mark.skipif(
    getattr(jax.devices()[0], "compute_capability", None) != "12.0",
    reason="the fused INT8 training kernels are built for SM120",
)
SIDE, BOARDS, C = 9, 13, 192          # 1053 tokens: eight 128-token tiles and a 29-token tail
EPS = 1e-5


def _cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _relative_error(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _kl(p, q):
    """Mean over the leading axes of KL(p || q) along the last one."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    return float(np.mean(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), axis=-1)))


def _rmsnorm(x, gamma, beta, eps=EPS):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps) * gamma + beta


def _ffn_reference(x, gamma, beta, w_gate, w_up, w_down):
    xf = x.astype(jnp.float32)
    xn = _rmsnorm(xf, gamma, beta)
    return xf + (jax.nn.silu(xn @ w_gate) * (xn @ w_up)) @ w_down


def _attention_reference(x, gamma, beta, w_qkv, w_out, affine, freq):
    """KataRoPEAttention in float32: Q/K RMSNorm with affine, learned 2D rotary embedding, 6 heads of 32."""
    b, s, c = x.shape
    xf = x.astype(jnp.float32)
    qkv = (_rmsnorm(xf, gamma, beta) @ w_qkv).reshape(b, s, 3, 6, 32)
    q = _rmsnorm(qkv[:, :, 0], affine[0], affine[1])
    k = _rmsnorm(qkv[:, :, 1], affine[2], affine[3])
    positions = jnp.arange(s)
    xs = (positions % SIDE).astype(jnp.float32) - (SIDE - 1) / 2
    ys = (positions // SIDE).astype(jnp.float32) - (SIDE - 1) / 2
    angle = xs[:, None, None] * freq[None, :, :, 0] + ys[:, None, None] * freq[None, :, :, 1]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    def rotate(t):
        return jnp.concatenate([t[..., :16] * cos - t[..., 16:] * sin, t[..., :16] * sin + t[..., 16:] * cos], axis=-1)

    logits = jnp.einsum("bqhd,bkhd->bhqk", rotate(q), rotate(k)) / jnp.sqrt(32.0)
    attended = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), qkv[:, :, 2]).reshape(b, s, c)
    return xf + attended @ w_out


def _inputs(seed, hidden=256):
    rng = np.random.default_rng(seed)
    tokens = BOARDS * SIDE * SIDE
    x = rng.normal(size=(BOARDS, SIDE * SIDE, C)).astype(np.float32)
    x *= np.exp(rng.normal(size=(BOARDS, SIDE * SIDE, 1))).astype(np.float32)
    x[0, 0] = 0                                   # a zero token: its scale must not divide by zero
    cot = rng.normal(size=x.shape).astype(np.float32)
    # Real loss cotangents span about four orders of magnitude across the tokens of one tile.
    cot *= np.geomspace(1e-4, 1.0, tokens, dtype=np.float32)[rng.permutation(tokens)].reshape(BOARDS, SIDE * SIDE, 1)
    cot[1, 3] = 0
    params = dict(
        gamma=(1 + 0.1 * rng.normal(size=C)).astype(np.float32), beta=(0.1 * rng.normal(size=C)).astype(np.float32),
        w_gate=(rng.normal(size=(C, hidden)) / np.sqrt(C)).astype(np.float32),
        w_up=(rng.normal(size=(C, hidden)) / np.sqrt(C)).astype(np.float32),
        w_down=(rng.normal(size=(hidden, C)) / np.sqrt(hidden)).astype(np.float32),
        w_qkv=(rng.normal(size=(C, 3 * C)) / np.sqrt(C)).astype(np.float32),
        w_out=(rng.normal(size=(C, C)) / np.sqrt(C)).astype(np.float32),
        affine=np.stack([1.5 + 0.1 * rng.normal(size=32), 0.1 * rng.normal(size=32),
                         1.5 + 0.1 * rng.normal(size=32), 0.1 * rng.normal(size=32)]).astype(np.float32),
        freq=(np.exp(rng.uniform(np.log(1 / 50), 0.0, size=(6, 16, 2))) * rng.choice([-1.0, 1.0], size=(6, 16, 2))).astype(np.float32),
    )
    params["w_gate"][:, 0] = 0                    # a zero weight row
    return jnp.asarray(x, jnp.bfloat16), jnp.asarray(cot), {k: jnp.asarray(v) for k, v in params.items()}


def _check_sublayer(fused, reference, x, cot, params, names, forward_tolerance, cosine_floor, draws=8):
    """Forward branch against the float sublayer, then every gradient: reproducible, random, and unbiased."""
    args = tuple(params[n] for n in names)

    @jax.jit
    def step(key, x, *args):
        y, back = jax.vjp(lambda *a: fused(*a, key), x, *args)
        return y, back(cot.astype(y.dtype))

    y_ref, back = jax.vjp(reference, x, *args)
    g_ref = back(cot)
    xf = np.asarray(x, np.float64)
    samples = [step(jax.random.key(i), x, *args) for i in range(draws)]
    replay = step(jax.random.key(0), x, *args)
    np.testing.assert_array_equal(np.asarray(samples[0][0], np.float32), np.asarray(replay[0], np.float32))
    for first, again in zip(samples[0][1], replay[1], strict=True):
        np.testing.assert_array_equal(np.asarray(first, np.float32), np.asarray(again, np.float32))
    # The forward pass rounds to nearest and does not depend on the key; the backward pass does.
    np.testing.assert_array_equal(np.asarray(samples[0][0], np.float32), np.asarray(samples[1][0], np.float32))
    assert not np.array_equal(np.asarray(samples[0][1][1], np.float32), np.asarray(samples[1][1][1], np.float32))
    branch = np.asarray(samples[0][0], np.float64) - xf
    assert _relative_error(branch, np.asarray(y_ref, np.float64) - xf) < forward_tolerance
    for index, name in enumerate(("x",) + names):
        got = [np.asarray(s[1][index], np.float64) for s in samples]
        want = np.asarray(g_ref[index], np.float64)
        assert all(np.isfinite(g).all() for g in got), name
        if index == 0:   # without the identity path, which would hide the branch behind the cotangent itself
            got, want = [g - np.asarray(cot, np.float64) for g in got], want - np.asarray(cot, np.float64)
        single, mean = _cosine(got[0], want), _cosine(np.mean(got, axis=0), want)
        assert single > cosine_floor, (name, single)
        assert mean > single - 1e-3, (name, single, mean)   # averaging the rounding never moves away from the target


@requires_sm120
def test_ffn_sublayer_matches_float_model_and_gradients():
    from scacchi.native_binned import kata_fused as kf

    x, cot, params = _inputs(0)
    names = ("gamma", "beta", "w_gate", "w_up", "w_down")
    _check_sublayer(lambda a, g, b, wg, wu, wd, key: kf.ffn_residual(a, g, b, wg, wu, wd, key, eps=EPS),
                    _ffn_reference, x, cot, params, names, forward_tolerance=0.03, cosine_floor=0.97)


@requires_sm120
@pytest.mark.parametrize("core,forward_tolerance,cosine_floor", [("bf16", 0.03, 0.97), ("int8", 0.08, 0.95)])
def test_attention_sublayer_matches_float_model_and_gradients(core, forward_tolerance, cosine_floor):
    from scacchi.native_binned import kata_fused as kf

    x, cot, params = _inputs(1)
    names = ("gamma", "beta", "w_qkv", "w_out", "affine", "freq")
    _check_sublayer(
        lambda a, g, b, wq, wo, aff, fr, key: kf.attention_residual(a, g, b, wq, wo, aff, fr, SIDE, SIDE, key,
                                                                    eps=EPS, qk_eps=EPS, core=core),
        _attention_reference, x, cot, params, names, forward_tolerance, cosine_floor)


@requires_sm120
def test_projection_forward_is_the_quantized_product():
    """qkv = (int8 xn) @ (int8 W) with the saved scales, exactly: checks every tile and weight-block layout."""
    from scacchi.native_binned import kata_fused as kf

    x, _, params = _inputs(2)
    flat = x.reshape((-1, C))
    qkv, (xnq, sx, rstd) = jax.jit(lambda a: kf.qkv_forward(a, params["gamma"], params["beta"], params["w_qkv"], EPS))(flat)
    rows = flat.shape[0]
    tiles = np.asarray(xnq).reshape(-1, 12, 128, 16)                      # weight-gradient layout: [panel][token slot]
    token = np.arange(128)
    slot = (token & ~0xF) | ((token & 2) << 2) | ((token >> 1) & 6) | (token & 1)
    xn_int8 = tiles[:, :, slot, :].transpose(0, 2, 1, 3).reshape(-1, C)[:rows]
    w_int8, w_scale = (np.asarray(v) for v in kf.quantize_rows(params["w_qkv"].T))
    xn = np.asarray(_rmsnorm(flat.astype(jnp.float32), params["gamma"], params["beta"]))
    assert np.max(np.abs(xn_int8.astype(np.float32) * np.asarray(sx)[:, None] - xn)) <= 0.51 * np.max(np.asarray(sx)) + 1e-6
    expected = (xn_int8.astype(np.int32) @ w_int8.astype(np.int32).T).astype(np.float32) * (np.asarray(sx)[:, None] * w_scale[None, :])
    np.testing.assert_array_equal(np.asarray(qkv, np.float32), np.asarray(jnp.asarray(expected, jnp.bfloat16), np.float32))
    assert np.isfinite(np.asarray(rstd)).all()


@requires_sm120
def test_two_digit_weight_gradient_keeps_light_tokens():
    """One token per tile with a cotangent 1024 times the others must not bury their part of the gradient.

    The cotangents are integers times a power of two per token, so their own INT8 rounding is exact and
    only the attended operand, which carries the token scale under one scale per tile, is tested.
    """
    from scacchi.native_binned import kata_fused as kf

    rng = np.random.default_rng(3)
    rows = 512
    attended = jnp.asarray(rng.normal(size=(rows, C)).astype(np.float32), jnp.bfloat16)
    codes = rng.integers(-127, 128, size=(rows, C)).astype(np.float32)
    codes[:, 0] = 127                                                      # every token's largest code
    light = np.ones(rows, bool)
    light[::128] = False
    dy = codes * np.where(light, 2.0 ** -20, 2.0 ** -10).astype(np.float32)[:, None]
    w_out = jnp.asarray((rng.normal(size=(C, C)) / np.sqrt(C)).astype(np.float32))
    got = np.asarray(jax.jit(lambda seed: kf.out_backward(jnp.asarray(dy, jnp.bfloat16), attended, w_out, seed)[1])(
        jnp.uint32(0)), np.float64)
    att = np.asarray(attended, np.float64)
    heavy_part = att[~light].T @ dy[~light].astype(np.float64)
    light_part = att[light].T @ dy[light].astype(np.float64)
    assert _relative_error(got, heavy_part + light_part) < 1e-3
    # With 7 bits under one tile scale the light tokens sit 8 times below one step and this cosine is about 0.2.
    assert _cosine(got - heavy_part, light_part) > 0.98


@requires_sm120
@pytest.mark.parametrize("stochastic", [False, True])
def test_weight_gradient_chunks_agree(stochastic):
    """Training batches span several weight-gradient chunks: a chunked backward must equal the single-chunk one.

    Two tiles per chunk over nine tiles covers later chunks reading saved operands at an offset,
    accumulation into the gradient, and a short last chunk. Rounding is seeded per tile, so token
    outputs are identical; weight gradients differ only in the order of their float partial sums.
    """
    from scacchi.native_binned import kata_fused as kf

    x, cot, params = _inputs(4)
    flat, dy = x.reshape((-1, C)), cot.reshape((-1, C)).astype(jnp.bfloat16)
    rng = np.random.default_rng(5)
    dqkv = jnp.asarray(rng.normal(size=(flat.shape[0], 3 * C)).astype(np.float32) * np.asarray(cot).reshape(-1, C)[:, :1],
                       jnp.bfloat16)
    attended = jnp.asarray(rng.normal(size=flat.shape).astype(np.float32), jnp.bfloat16)
    ffn = (params["w_gate"], params["w_up"], params["w_down"])
    _, ffn_saved = kf.ffn_forward(flat, params["gamma"], params["beta"], kf.FfnWeights(*ffn), EPS)
    _, qkv_saved = kf.qkv_forward(flat, params["gamma"], params["beta"], params["w_qkv"], EPS)
    seed = jnp.uint32(9)
    calls = {
        "ffn": lambda chunk: kf.ffn_backward(dy, ffn_saved, kf.FfnGradWeights(*ffn), seed, stochastic=stochastic, chunk_tiles=chunk)[:3],
        "out": lambda chunk: kf.out_backward(dy, attended, params["w_out"], seed, stochastic=stochastic, chunk_tiles=chunk)[:2],
        "qkv": lambda chunk: kf.qkv_backward(dqkv, qkv_saved, params["w_qkv"], seed, stochastic=stochastic, chunk_tiles=chunk)[:2],
    }
    for name, call in calls.items():
        whole, chunked = call(None), call(2)
        np.testing.assert_array_equal(np.asarray(whole[0], np.float32), np.asarray(chunked[0], np.float32), err_msg=name)
        for a, b in zip(whole[1:], chunked[1:], strict=True):
            assert _relative_error(b, a) < 1e-5, name


def test_fused_attention_rejects_other_shapes():
    from scacchi.native_binned import kata_fused as kf

    with pytest.raises(ValueError, match="fused attention expects"):
        kf.rotary_attention(jnp.zeros((2, 81, 3, 4, 32), jnp.bfloat16), jnp.ones((4, 32)), jnp.ones((4, 16, 2)), 9, 9,
                            jax.random.key(0))
    with pytest.raises(ValueError, match="BF16"):
        kf.rotary_attention(jnp.zeros((2, 81, 3, 6, 32), jnp.float32), jnp.ones((4, 32)), jnp.ones((6, 16, 2)), 9, 9,
                            jax.random.key(0))


def test_fused_kernel_option_requires_the_flat_go_trunk():
    from scacchi.types import ModelConfig

    assert ModelConfig(network="aznet_kata_transformer", transformer_training_kernel="int8_fused")
    with pytest.raises(ValueError, match="Unknown model.transformer_training_kernel"):
        ModelConfig(network="aznet_kata_transformer", transformer_training_kernel="int8_fuse")


# ---- Inference: the board-resident trunk kernel and the evaluator built on it -------------------------------
def _hex_model(side, *, blocks=2, ffn=256, seed=0, canonicalize=True, game="hex", actions=None):
    from flax import nnx

    from scacchi.envs import make_env
    from scacchi.network import AZKataTransformerBinnedNet
    from scacchi.types import BinConfig

    env = make_env("hex", side) if game == "hex" else make_env(game, None)
    model = AZKataTransformerBinnedNet(
        actions or env.num_actions, env.observation_shape, num_channels=C, num_blocks=blocks, ffn_channels=ffn, num_heads=6,
        inner_blocks=1, qk_norm=True, bins=BinConfig(count=9), dtype=jnp.bfloat16, canonicalize_hex_color=canonicalize,
        rngs=nnx.Rngs(seed),
    )
    key = jax.random.PRNGKey(seed + 101)
    head = model.policy_q_head
    zero_init = [head.policy_conv, head.q_conv, model.value_head.out]
    if head.pass_policy is not None:
        zero_init += [head.pass_policy, head.pass_q]
    for i, layer in enumerate(zero_init):
        layer.kernel[...] = (0.2 * jax.random.normal(jax.random.fold_in(key, i), layer.kernel[...].shape)).astype(layer.kernel[...].dtype)
    for i, block in enumerate(model.blocks):   # the residual branches start near zero: give them weight
        for j, layer in enumerate((block.attns[0].out_proj, block.ffns[0].w_down)):
            shape = layer.kernel[...].shape
            layer.kernel[...] = (jax.random.normal(jax.random.fold_in(key, 10 + 2 * i + j), shape) / np.sqrt(shape[0])).astype(layer.kernel[...].dtype)
    return env, model


def _hex_observations(batch, side, seed):
    rng = np.random.default_rng(seed)
    stones = rng.integers(0, 3, size=(batch, side, side))
    obs = np.zeros((batch, side, side, 4), np.bool_)
    obs[..., 0], obs[..., 1] = stones == 1, stones == 2
    obs[..., 2] = (np.arange(batch) % 2)[:, None, None]
    return jnp.asarray(obs)


def _stem(model, obs):
    from scacchi.network import _canonicalize_hex_obs

    x_in, _ = _canonicalize_hex_obs(obs, enabled=model.canonicalize_hex_color, num_actions=model.num_actions)
    h = model.conv(x_in.astype(model.dtype))
    return h.reshape((h.shape[0], -1, h.shape[-1]))


@requires_sm120
@pytest.mark.parametrize("side,boards", [(5, 173), (9, 173), (9, 1)])
def test_inference_trunk_ffn_sublayers_equal_the_training_forward(side, boards):
    """Without attention the board-resident kernel is the tile kernels' arithmetic exactly, on any board size.

    173 boards is more than one per SM with a remainder; boards smaller than 96 cells exercise the zero rows.
    """
    from scacchi.native_binned import kata_fused as kf

    _, model = _hex_model(side, seed=side)
    seq = _stem(model, _hex_observations(boards, side, seed=1))
    x = seq.reshape((-1, C))
    for block in model.blocks:
        ffn = block.ffns[0]
        x, _ = kf.ffn_forward(x, ffn.norm.scale[...], ffn.norm.bias[...],
                              kf.FfnWeights(ffn.w_gate.kernel[...], ffn.w_up.kernel[...], ffn.w_down.kernel[...]), ffn.norm.eps)
    got = kf.trunk_forward(seq, kf.pack_net(model), attention=False)
    np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(x, np.float32).reshape(seq.shape))


@requires_sm120
@pytest.mark.parametrize("side", [5, 7, 9])
def test_inference_trunk_matches_the_chain_and_bf16(side):
    from scacchi.native_binned import kata_fused as kf

    _, model = _hex_model(side, seed=side + 3)
    seq = _stem(model, _hex_observations(173, side, seed=2))
    got = np.asarray(kf.trunk_forward(seq, kf.pack_net(model)), np.float64)
    chain = np.asarray(kf._chain_trunk(model)(seq), np.float64)
    cells = np.arange(side * side)
    s_x = jnp.asarray(cells % side - (side - 1) / 2, jnp.float32)
    s_y = jnp.asarray(cells // side - (side - 1) / 2, jnp.float32)
    ref = np.asarray(model._apply_blocks(seq, s_x, s_y, "xla", None), np.float64)
    base = np.asarray(seq, np.float64)
    assert np.isfinite(got).all()
    # Same quantized arithmetic as the chain except where the chain rounds Q/K/V and attended to BF16 in between.
    assert _relative_error(got - base, chain - base) < 0.03
    assert _cosine(got - base, ref - base) > 0.997
    assert _relative_error(got - base, ref - base) < 0.08


def _random_planes(batch, shape, seed):
    return jnp.asarray(np.random.default_rng(seed).random((batch, *shape)) < 0.25)


@requires_sm120
@pytest.mark.parametrize("game,side", [("hex", 9), ("hex", 6), ("go_9x9", 9)])
def test_fused_stem_matches_the_xla_stem(game, side):
    """3x3 convolution of the planes plus the constant plane, borders included; 5 planes (Hex) and 18 (Go)."""
    from scacchi.native_binned import kata_fused as kf

    env, model = _hex_model(side, seed=7, canonicalize=False, game=game)
    packed = kf.pack_net(model)
    assert packed.edges
    obs = _random_planes(173, env.observation_shape, seed=4)
    ref = np.asarray(_stem(model, obs), np.float64)
    got = np.asarray(kf.stem_forward(obs, packed), np.float64)
    assert _relative_error(got, ref) < 0.03          # INT8 weights against the BF16 convolution
    blank = np.asarray(kf.stem_forward(jnp.zeros_like(obs), packed), np.float64)
    np.testing.assert_allclose(blank, np.asarray(_stem(model, jnp.zeros_like(obs)), np.float64), atol=0.05, rtol=0.03)


@requires_sm120
@pytest.mark.parametrize("game,side,extra_action", [("hex", 7, True), ("hex", 7, False), ("go_9x9", 9, True)])
def test_fused_heads_match_the_xla_heads(game, side, extra_action):
    """Policy, value and Q beliefs from the same stream, with and without the action beyond the cells (Go's pass)."""
    from scacchi import binned
    from scacchi.native_binned import kata_fused as kf

    env, model = _hex_model(side, seed=8, canonicalize=False, game=game, actions=None if extra_action else side * side)
    packed = kf.pack_net(model)
    assert packed.edges and packed.actions == side * side + int(extra_action)
    seq = _stem(model, _random_planes(173, env.observation_shape, seed=5))
    h = jax.nn.silu(model.final_norm(seq)).reshape((seq.shape[0], side, side, C))
    ref_logits, ref_q = model.policy_q_head(h, is_white=None)
    ref_v = binned.from_logits(model.value_head(h))
    logits, value, value_probs, action_probs = kf.heads_forward(seq, packed)
    assert logits.shape == (173, packed.actions) and action_probs.shape == (173, packed.actions, 9)
    # INT8 inputs and weights of the three convolutions against BF16: means over boards, which do not move with
    # the seed the way a maximum over thousands of logits does (measured 0.00002, 0.0001 and 0.00004; 1-3%).
    assert _kl(jax.nn.softmax(ref_logits.astype(jnp.float32)), jax.nn.softmax(logits)) < 1e-4
    assert _kl(ref_v, value_probs) < 4e-4
    assert _kl(binned.from_logits(ref_q), action_probs) < 1.5e-4
    assert _relative_error(logits, ref_logits) < 0.06
    np.testing.assert_allclose(np.asarray(jnp.sum(value_probs, axis=-1)), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(jnp.sum(action_probs, axis=-1)), 1.0, atol=1e-5)
    support = jnp.asarray(binned.support(model.bins))
    np.testing.assert_allclose(np.asarray(value), np.asarray(2.0 * binned.mean(value_probs, support) - 1.0), atol=1e-5)


@requires_sm120
@pytest.mark.parametrize("game,canonicalize", [("hex", True), ("hex", False), ("go_9x9", False)])
def test_fused_evaluator_matches_the_bf16_model(game, canonicalize):
    """With canonicalized Hex colours the stem and heads stay in XLA; otherwise the whole network is one kernel."""
    from scacchi.native_binned import kata_fused as kf

    side = 9
    env, model = _hex_model(side, blocks=4, ffn=512, seed=5, canonicalize=canonicalize, game=game)
    assert kf.supports_fused_trunk(model)
    assert kf.pack_net(model).edges == (not canonicalize)
    obs = _hex_observations(64, side, seed=3) if game == "hex" else _random_planes(64, env.observation_shape, seed=3)
    ref = model(obs, train=False)
    out = kf.make_kata_fused_evaluator(model)(obs)
    assert out.logits.shape == (64, env.num_actions) and out.alpha_q.shape == ref.action_probs.shape
    # The whole network in INT8 against BF16 (measured over three seeds: at most 0.00014, 0.0004 and 0.0003; 10%).
    assert _kl(jax.nn.softmax(ref.logits.astype(jnp.float32)), jax.nn.softmax(out.logits)) < 5e-4
    assert _kl(ref.value_probs, out.alpha_v) < 1.5e-3
    assert _kl(ref.action_probs, out.alpha_q) < 1e-3
    assert _relative_error(out.logits, ref.logits) < 0.2
    np.testing.assert_allclose(np.asarray(jnp.sum(out.alpha_v, axis=-1)), 1.0, atol=1e-5)


@requires_sm120
@pytest.mark.parametrize("game,side", [("hex", 5), ("hex", 6), ("go_9x9", 9)])
def test_fused_network_equals_its_parts(game, side):
    """The stream is BF16 in shared memory at both cuts, so one launch and three give the same bits.

    A board smaller than 9x9 leaves most warps idle in places, which is what exposed a missing barrier."""
    from scacchi.native_binned import kata_fused as kf

    env, model = _hex_model(side, blocks=3, seed=11, canonicalize=False, game=game)
    packed = kf.pack_net(model)
    obs = _random_planes(533, env.observation_shape, seed=6)
    whole = kf.net_forward(obs, packed)
    stream = kf.stem_forward(obs, packed)
    parts = (
        kf.heads_forward(kf.trunk_forward(stream, packed), packed),
        kf.heads_forward(kf.stem_forward(obs, packed, layers=packed.layers), packed),
        kf.heads_forward(stream, packed, layers=packed.layers),
    )
    for part in parts:
        for a, b in zip(whole, part, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(np.asarray(kf.trunk_forward(stream, packed, layers=0), np.float32), np.asarray(stream, np.float32))
    # The evaluator's three choices of what runs in the kernel: everything is `whole`; with an XLA stem the
    # kernel's trunk and heads are one launch on that stem's stream; with XLA heads too only the arithmetic of
    # the stem and heads differs.
    ref = kf.make_kata_fused_evaluator(model)(obs)
    np.testing.assert_array_equal(np.asarray(ref.logits), np.asarray(whole[0]))
    xla_stream = _stem(model, obs)
    out = kf.make_kata_fused_evaluator(model, edges="heads")(obs)
    for a, b in zip((out.logits, out.value, out.alpha_v, out.alpha_q), kf.heads_forward(xla_stream, packed, layers=packed.layers), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for edges in ("heads", "xla"):
        out = kf.make_kata_fused_evaluator(model, edges=edges)(obs)
        assert _kl(ref.alpha_v, out.alpha_v) < 1e-3 and _kl(ref.alpha_q, out.alpha_q) < 1e-3, edges
    with pytest.raises(ValueError, match="unknown choice of fused edges"):
        kf.make_kata_fused_evaluator(model, edges="stem")


def test_fused_trunk_rejects_larger_boards():
    from scacchi.native_binned import kata_fused as kf

    _, model = _hex_model(10, blocks=1)
    assert not kf.supports_fused_trunk(model)
    with pytest.raises(ValueError, match="at most 81 cells"):
        kf.make_kata_fused_evaluator(model)
