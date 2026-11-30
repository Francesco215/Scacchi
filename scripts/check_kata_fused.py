"""Numerical checks of the fused signed-INT8 training kernels on the real Go9 checkpoint.

Two levels, per kernel:
  1. against a NumPy emulation of the same quantized arithmetic (should agree to rounding flips);
  2. against the BF16 model and its autodiff (shows what quantization costs).

Run from the repo root:  PYTHONPATH=. python scripts/check_kata_fused.py --checkpoint <dir>/1099
"""
import argparse
from pathlib import Path

from scacchi.train import jax  # sets the XLA flags before JAX starts
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from hydra import compose, initialize_config_dir

from scacchi.checkpoint import _checkpoint_manager_options
from scacchi.envs import make_env
from scacchi.native_binned import kata_fused as kf
from scacchi.network import build_model
from scacchi.types import load_config

ROOT = Path(__file__).resolve().parents[1]
F32 = np.float32


def load_model(checkpoint: Path | None):
    with initialize_config_dir(config_dir=str(ROOT / "scacchi/configs"), version_base=None):
        config = load_config(compose(config_name="go9_katatf"))
    env = make_env(config.env.id, config.env.board_size)
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape,
                        rngs=nnx.Rngs(config.run.seed))
    if checkpoint is not None:
        checkpoint = checkpoint.resolve()
        with ocp.CheckpointManager(checkpoint.parent, options=_checkpoint_manager_options(read_only=True)) as manager:
            result = manager.restore(int(checkpoint.name), args=ocp.args.Composite(
                model=ocp.args.StandardRestore(nnx.state(model))))
        nnx.update(model, result["model"])
    return config, env, model


def real_observations(config, env, model, boards: int) -> np.ndarray:
    """Positions from one self-play rollout of the restored model, cached on disk."""
    cache = ROOT / "outputs" / "go9_checks" / f"go9_obs_{boards}.npy"
    if cache.is_file():
        return np.load(cache)
    from scacchi.play import make_selfplay

    data = make_selfplay(env, config)(model, jax.random.PRNGKey(0))
    obs = np.asarray(data.obs).reshape((-1, *data.obs.shape[2:]))
    rng = np.random.default_rng(0)
    obs = obs[rng.permutation(obs.shape[0])[:boards]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, obs)
    return obs


def residual_streams(model, obs):
    """BF16 residual stream entering each attention and FFN sublayer, and the trunk output."""
    hh, ww = obs.shape[1], obs.shape[2]
    idx = jnp.arange(hh * ww, dtype=jnp.int32)
    s_y = (idx // ww).astype(jnp.float32) - 0.5 * (hh - 1)
    s_x = (idx % ww).astype(jnp.float32) - 0.5 * (ww - 1)
    x_in = jnp.concatenate([obs, jnp.ones_like(obs[..., :1])], axis=-1)
    h = model.conv(x_in.astype(model.dtype))
    seq = h.reshape((h.shape[0], hh * ww, h.shape[-1]))
    attn_in, ffn_in = [], []
    for block in model.blocks:
        attn_in.append(seq)
        seq = seq + block.attns[0](seq, s_x, s_y)
        ffn_in.append(seq)
        seq = seq + block.ffns[0](seq)
    return attn_in, ffn_in, seq, (s_x, s_y)


def fma(a, b, c):
    return (a.astype(np.float64) * np.float64(b) + c.astype(np.float64)).astype(F32)


def emulate_ffn_forward(x, gamma, beta, w: kf.FfnWeights, eps, xnq=None, sx=None):
    """NumPy model of ffn_fwd_kernel. With xnq/sx given, later stages are checked on exact inputs."""
    xf = np.asarray(x, F32)
    r = (1.0 / np.sqrt(np.mean(xf.astype(np.float64) ** 2, axis=1) + eps)).astype(F32)
    xn = fma(xf * r[:, None], gamma[None, :], np.broadcast_to(beta, xf.shape))
    peak = np.max(np.abs(xn), axis=1)
    q_emu = np.rint(xn * (F32(127.0) / peak)[:, None]).astype(np.int8)
    s_emu = peak * F32(1.0 / 127.0)
    if xnq is None:
        xnq, sx = q_emu, s_emu
    wgu, sgu, wd, sd = (np.asarray(v) for v in (w.wgu_q, w.sgu, w.wd_q, w.sd))
    hidden = wd.shape[1]
    acc = xnq.astype(np.int32) @ wgu.astype(np.int32).T
    gu = acc.astype(F32) * (sx[:, None] * sgu[None, :])
    blocks = gu.reshape(gu.shape[0], hidden // 64, 2, 64)
    g, u = blocks[:, :, 0], blocks[:, :, 1]                     # [M, groups, 64]
    with np.errstate(over="ignore"):
        sig = (F32(1.0) / (F32(1.0) + np.exp(-g, dtype=F32))).astype(F32)
    s = g * sig * u
    pk = np.max(np.abs(s), axis=2)                              # [M, groups]
    inv = np.where(pk > 0, F32(127.0) / np.where(pk > 0, pk, 1), 0).astype(F32)
    sq = np.rint(s * inv[:, :, None]).astype(np.int8)
    ss = np.where(pk > 0, pk * F32(1.0 / 127.0), 1).astype(F32)
    fa = np.zeros((xf.shape[0], 192), F32)
    for grp in range(hidden // 64):
        ka = sq[:, grp].astype(np.int32) @ wd[:, grp * 64:(grp + 1) * 64].astype(np.int32).T
        fa = fma(ka.astype(F32), ss[:, grp:grp + 1], fa)
    y = fma(fa, sd[None, :], xf).astype(ml_dtypes.bfloat16)
    return dict(xnq=q_emu, sx=s_emu, rstd=r, g=g, u=u, s=s.reshape(xf.shape[0], hidden), y=y)


def token_slot(t):
    return (t & ~0xF) | ((t & 2) << 2) | ((t >> 1) & 6) | (t & 1)


def from_tiles(raw, width):
    """Weight-gradient operand tiles [tiles][width / 16 panels][128 slots][16] -> row-major [tiles * 128, width]."""
    tiles = np.asarray(raw).reshape(-1, width // 16, 128, 16)
    return tiles[:, :, token_slot(np.arange(128)), :].transpose(0, 2, 1, 3).reshape(-1, width)


def decode_gu(raw):
    """Saved E4M3 bytes [M, 2F] -> (g, u) as [M, groups, 64]. Per group: 4 bytes per channel pair, g g u u."""
    v = np.asarray(raw).view(ml_dtypes.float8_e4m3fn).astype(F32)
    words = v.reshape(v.shape[0], -1, 32, 4)
    return words[..., :2].reshape(v.shape[0], -1, 64), words[..., 2:].reshape(v.shape[0], -1, 64)


def encode_e4m3(v):
    return np.clip(v, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(F32)


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def rel_err(a, ref):
    a, ref = np.asarray(a, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(a - ref) / (np.linalg.norm(ref) + 1e-300))


def check_ffn_forward(model, ffn_in, block_index: int):
    ffn = model.blocks[block_index].ffns[0]
    x = ffn_in[block_index]
    x2 = x.reshape((-1, x.shape[-1]))
    gamma, beta = ffn.norm.scale[...], ffn.norm.bias[...]
    weights = kf.FfnWeights(ffn.w_gate.kernel[...], ffn.w_up.kernel[...], ffn.w_down.kernel[...])
    y, (xnq, sx, rstd, gu) = jax.jit(lambda a: kf.ffn_forward(a, gamma, beta, weights, ffn.norm.eps))(x2)
    y, xnq, sx, rstd, gu = (np.asarray(v) for v in (y, xnq, sx, rstd, gu))
    xnq = from_tiles(xnq, 192)[: x2.shape[0]]
    xnp = np.asarray(x2)
    args = (xnp, np.asarray(gamma, F32), np.asarray(beta, F32), weights, ffn.norm.eps)
    free = emulate_ffn_forward(*args)
    pinned = emulate_ffn_forward(*args, xnq=xnq, sx=sx)
    branch = np.asarray(y, F32) - np.asarray(xnp, F32)
    branch_emu = np.asarray(pinned["y"], F32) - np.asarray(xnp, F32)
    ref = np.asarray(ffn(x), F32).reshape(branch.shape)
    g_kernel, u_kernel = decode_gu(gu)
    gu_kernel = np.stack([g_kernel, u_kernel])
    gu_emu = np.stack([pinned["g"], pinned["u"]])
    print(f"block {block_index} FFN forward, {x2.shape[0]} tokens")
    print(f"  xn int8 vs emulation       : {np.mean(xnq != free['xnq']) * 100:.4f}% differ, max |diff| "
          f"{int(np.max(np.abs(xnq.astype(int) - free['xnq'].astype(int))))}; rstd rel err {rel_err(rstd, free['rstd']):.1e}")
    print(f"  saved g,u (E4M3) vs emu    : {np.mean(gu_kernel != encode_e4m3(gu_emu)) * 100:.4f}% differ; "
          f"rel err to unrounded {rel_err(gu_kernel, gu_emu):.3f}; max |g,u| {np.max(np.abs(gu_emu)):.1f}")
    print(f"  y vs emulation (same xn)   : {np.mean(y.view(np.uint16) != pinned['y'].view(np.uint16)) * 100:.4f}% of BF16 "
          f"values differ; branch rel err {rel_err(branch, branch_emu):.2e}")
    print(f"  branch vs BF16 model       : cosine {cosine(branch, ref):.5f}, rel err {rel_err(branch, ref):.4f}, "
          f"norm ratio {np.linalg.norm(branch) / np.linalg.norm(ref):.4f}")
    return dict(x=x2, y=y, saved=(xnq, sx, rstd, gu), weights=weights)


def quant_half_up(v, peak):
    """The kernels' deterministic rounding: floor(v * (127 / peak) + 0.5) in float32."""
    inv = np.where(peak > 0, F32(127.0) / np.where(peak > 0, peak, 1), 0).astype(F32)
    return np.floor((v * inv).astype(F32) + F32(0.5)).astype(np.int8), np.where(peak > 0, peak * F32(1.0 / 127.0), 1).astype(F32)


def quant_half_up2(v, peak):
    """Deterministic rounding of the two-digit operands: floor(v * (16319 / peak) + 0.5), and the low digit's scale."""
    inv = np.where(peak > 0, F32(16319.0) / np.where(peak > 0, peak, 1), 0).astype(F32)
    return (np.floor((v * inv).astype(F32) + F32(0.5)).astype(np.int32),
            np.where(peak > 0, peak * F32(1.0 / 16319.0), 1).astype(F32))


def from_digits(raw, width):
    """Two-digit operand tiles [tiles][2][width / 16 panels][128 slots][16] -> row-major 128 * high + low."""
    both = from_tiles(raw, 2 * width)
    return both[:, :width].astype(np.int32) * 128 + both[:, width:].astype(np.int32)


def swiglu_terms(g, u):
    """sigmoid/SiLU exactly as the kernels chain them (the kernels use the hardware tanh, off by < 4e-6)."""
    sig = fma(np.tanh(F32(0.5) * g).astype(F32), F32(0.5), np.full_like(g, 0.5))
    silu = (g * sig).astype(F32)
    dsilu = fma(silu, (F32(1.0) - sig).astype(F32), sig)
    return silu, dsilu


def emulate_ffn_backward(dy, saved, gw: kf.FfnGradWeights):
    """NumPy model of ffn_bwd_kernel + dw_kernel in deterministic-rounding mode, on the kernel's saved forward state."""
    xnq, sx, _, gu = (np.asarray(v) for v in saved)
    wdt, swdt, wgt, swgt = (np.asarray(v) for v in (gw.wdt_q, gw.swdt, gw.wgt_q, gw.swgt))
    rows, hidden = sx.shape[0], wdt.shape[0]
    xnq = from_tiles(xnq, 192)[:rows]
    groups, tiles = hidden // 64, -(-rows // 128)
    dyf = np.asarray(dy, F32)
    dyq, sdy = quant_half_up(dyf, np.max(np.abs(dyf), axis=1, keepdims=True))
    sdy = sdy[:, 0]
    ds = (dyq.astype(np.int32) @ wdt.astype(np.int32).T).astype(F32) * (sdy[:, None] * swdt[None, :])
    g, u = decode_gu(gu)                                              # [M, groups, 64]
    silu, dsilu = swiglu_terms(g, u)
    dsx = ds.reshape(rows, groups, 64) * sx[:, None, None]
    vg, vu = dsx * dsilu * u, dsx * silu
    vs = silu * u * sdy[:, None, None]
    pad = tiles * 128 - rows
    def tile_peak(*vals):
        m = np.max(np.stack([np.abs(v) for v in vals]), axis=(0, 3))  # [M, groups]
        return np.max(np.pad(m, ((0, pad), (0, 0))).reshape(tiles, 128, groups), axis=1)   # [tiles, groups]
    pkg, pks = tile_peak(vg, vu), tile_peak(vs)
    row_tile = np.arange(rows) // 128
    gq, tg = quant_half_up(vg, pkg[row_tile][:, :, None])
    uq, _ = quant_half_up(vu, pkg[row_tile][:, :, None])
    sq, _ = quant_half_up2(vs, pks[row_tile][:, :, None])
    tg = np.where(pkg > 0, (pkg * F32(1.0 / 127.0)).astype(F32), 1).astype(F32)
    ts = np.where(pks > 0, (pks * F32(1.0 / 16319.0)).astype(F32), 1).astype(F32)
    dgq = np.concatenate([gq, uq], axis=2)                            # [M, groups, 128] paired
    fa = np.zeros((rows, 192), F32)
    for grp in range(groups):
        ka = dgq[:, grp].astype(np.int32) @ wgt[:, grp * 128:(grp + 1) * 128].astype(np.int32).T
        fa = fma(ka.astype(F32), tg[row_tile, grp][:, None], fa)
    dxn = (fa * swgt[None, :] * (F32(1.0) / sx)[:, None]).astype(ml_dtypes.bfloat16)
    dwgu = np.zeros((2 * hidden, 192), np.float64)
    dwd = np.zeros((hidden, 192), np.float64)
    dgq2, sq2 = dgq.reshape(rows, 2 * hidden), sq.reshape(rows, hidden)
    for t in range(tiles):
        sl = slice(t * 128, min(rows, (t + 1) * 128))
        dwgu += (dgq2[sl].astype(np.int32).T @ xnq[sl].astype(np.int32)) * np.repeat(tg[t], 128)[:, None].astype(np.float64)
        dwd += (sq2[sl].astype(np.int64).T @ dyq[sl].astype(np.int64)) * np.repeat(ts[t], 64)[:, None].astype(np.float64)
    return dict(dyq=dyq, dgq=dgq2, spq=sq2, tg=tg, ts=ts, dxn=dxn, dwgu=dwgu, dwd=dwd)


def expected_ffn_backward(dy, saved, gw: kf.FfnGradWeights):
    """What stochastic rounding averages to: float cotangents through the quantized weights and saved forward state."""
    xnq, sx, _, gu = (np.asarray(v) for v in saved)
    wdt = np.asarray(gw.wdt_q, np.float64) * np.asarray(gw.swdt, np.float64)[:, None]      # [F, 192]
    wgt = np.asarray(gw.wgt_q, np.float64) * np.asarray(gw.swgt, np.float64)[:, None]      # [192, 2F] paired columns
    dyf = np.asarray(dy, np.float64)
    rows, hidden = sx.shape[0], wdt.shape[0]
    xnq = from_tiles(xnq, 192)[:rows]
    ds = dyf @ wdt.T
    g, u = decode_gu(gu)
    silu, dsilu = swiglu_terms(g, u)
    ds3 = ds.reshape(rows, hidden // 64, 64)
    dgu = np.concatenate([ds3 * dsilu * u, ds3 * silu], axis=2).reshape(rows, 2 * hidden)
    s_val = (silu.astype(np.float64) * u).reshape(rows, hidden)
    xn = xnq.astype(np.float64) * sx.astype(np.float64)[:, None]
    return dict(dxn=dgu @ wgt.T, dwgu=dgu.T @ xn, dwd=s_val.T @ dyf)


def ffn_reference(x, gamma, beta, w_gate, w_up, w_down, eps):
    """The model's BF16 FFN sublayer with its residual (KataSwiGLU in scacchi/network.py)."""
    xn = kf.rmsnorm(x, gamma, beta, eps).astype(x.dtype)
    w_gu = jnp.concatenate([w_gate, w_up], axis=-1).astype(xn.dtype)
    g, u = jnp.split(jnp.matmul(xn, w_gu, preferred_element_type=xn.dtype), 2, axis=-1)
    return x + jnp.matmul(jax.nn.silu(g) * u, w_down.astype(xn.dtype), preferred_element_type=xn.dtype)


def check_ffn_backward(model, ffn_in, block_index: int, draws: int = 16):
    ffn = model.blocks[block_index].ffns[0]
    x = ffn_in[block_index]
    x2 = x.reshape((-1, x.shape[-1]))
    rows = x2.shape[0]
    params = (ffn.norm.scale[...], ffn.norm.bias[...], ffn.w_gate.kernel[...], ffn.w_up.kernel[...], ffn.w_down.kernel[...])
    eps = ffn.norm.eps
    # A cotangent with strong per-token variation, as real loss gradients have.
    k1, k2 = jax.random.split(jax.random.PRNGKey(11 + block_index))
    dy = (jax.random.normal(k1, x2.shape) * jnp.exp(1.5 * jax.random.normal(k2, (rows, 1))) * 1e-3).astype(x2.dtype)

    weights = kf.FfnWeights(*params[2:])
    gw = kf.FfnGradWeights(*params[2:])
    _, saved = jax.jit(lambda a: kf.ffn_forward(a, params[0], params[1], weights, eps))(x2)
    dxn, dwgu, dwd, scratch = jax.jit(lambda d: kf.ffn_backward(d, saved, gw, 0, stochastic=False))(dy)
    emu = emulate_ffn_backward(np.asarray(dy), saved, gw)
    exp = expected_ffn_backward(np.asarray(dy), saved, gw)
    print(f"block {block_index} FFN backward, {rows} tokens")
    if rows <= 2 * kf.sm_count() * 128:   # one chunk: the scratch operands cover the whole batch
        dyq, spq, ts, dgq, tg, _ = (np.asarray(v) for v in scratch)
        hidden = spq.shape[1] // 2
        ts = ts.reshape(-1, 2, hidden // 64)[:, 1]
        for name, got, want in (("dy int8", from_tiles(dyq, 192)[:rows], emu["dyq"]),
                                ("[dG|dU] int8", from_tiles(dgq, 2 * hidden)[:rows], emu["dgq"]),
                                ("S' 2 digits", from_digits(spq, hidden)[:rows], emu["spq"])):
            print(f"  {name:14s} vs emulation : {np.mean(got != want) * 100:.4f}% differ, max |diff| "
                  f"{int(np.max(np.abs(got.astype(int) - want.astype(int))))}")
        print(f"  tile scales vs emulation    : tg rel err {rel_err(tg.reshape(emu['tg'].shape), emu['tg']):.1e}, "
              f"ts rel err {rel_err(ts.reshape(emu['ts'].shape), emu['ts']):.1e}")
    for name, got in (("dxn", dxn), ("dW gate/up", dwgu), ("dW down", dwd)):
        key = {"dxn": "dxn", "dW gate/up": "dwgu", "dW down": "dwd"}[name]
        print(f"  {name:11s} deterministic  : vs emulation rel err {rel_err(got, emu[key]):.2e}; "
              f"vs float cotangents rel err {rel_err(got, exp[key]):.4f}, cosine {cosine(got, exp[key]):.6f}")

    # Stochastic rounding: the mean over draws must approach the float-cotangent result like 1/sqrt(draws).
    run = jax.jit(lambda d, seed: kf.ffn_backward(d, saved, gw, seed, stochastic=True)[:3])
    sums = [np.zeros_like(exp[k]) for k in ("dxn", "dwgu", "dwd")]
    line = {k: [] for k in ("dxn", "dwgu", "dwd")}
    for draw in range(1, draws + 1):
        out = run(dy, jnp.uint32(1000 + draw))
        for acc, v in zip(sums, out):
            acc += np.asarray(v, np.float64)
        if draw in (1, 4, 16, 64):
            for k, acc in zip(("dxn", "dwgu", "dwd"), sums):
                line[k].append(f"{draw}: {rel_err(acc / draw, exp[k]):.4f}")
    for k in ("dxn", "dwgu", "dwd"):
        print(f"  {k:5s} stochastic, rel err of the mean over draws -> " + "   ".join(line[k]))

    # End to end through the custom gradient, against autodiff of the BF16 sublayer.
    def loss_ref(a, *ps):
        return jnp.sum(ffn_reference(a, *ps, eps).astype(jnp.float32) * dy.astype(jnp.float32))
    def loss_int8(a, *ps):
        return jnp.sum(kf.ffn_residual(a, *ps, jax.random.PRNGKey(5), eps=eps).astype(jnp.float32) * dy.astype(jnp.float32))
    ref = jax.jit(jax.grad(loss_ref, argnums=tuple(range(6))))(x2, *params)
    got = jax.jit(jax.grad(loss_int8, argnums=tuple(range(6))))(x2, *params)
    names = ("dx", "d gamma", "d beta", "dW gate", "dW up", "dW down")
    print("  custom gradient vs BF16 autodiff (cosine, norm ratio): " + "; ".join(
        f"{n} {cosine(a, b):.4f} {np.linalg.norm(np.asarray(a, np.float64)) / np.linalg.norm(np.asarray(b, np.float64)):.3f}"
        for n, a, b in zip(names, got, ref)))
    branch = lambda a, b: (np.asarray(a, np.float64) - np.asarray(dy, np.float64), np.asarray(b, np.float64) - np.asarray(dy, np.float64))
    bg, br = branch(got[0], ref[0])
    print(f"  dx branch only (without the identity path): cosine {cosine(bg, br):.4f}, norm ratio {np.linalg.norm(bg) / np.linalg.norm(br):.3f}")


def attention_parts(model, attn_in, block_index: int):
    attn = model.blocks[block_index].attns[0]
    x = attn_in[block_index]
    w_qkv = jnp.concatenate([attn.q_proj.kernel[...], attn.k_proj.kernel[...], attn.v_proj.kernel[...]], axis=-1)
    affine = jnp.stack([attn.q_norm.scale[...], attn.q_norm.bias[...],
                        attn.k_norm.scale[...], attn.k_norm.bias[...]]).astype(jnp.float32)
    return attn, x, w_qkv, attn.out_proj.kernel[...], affine, attn.rope_freqs[...].astype(jnp.float32)


def attention_reference(x, gamma, beta, w_qkv, w_out, affine, freq, eps, qk_eps, side):
    """The model's BF16 attention sublayer with its residual (fused Pallas core)."""
    from scacchi.native_binned.kata_rotary_attention import rotary_attention
    b, s, c = x.shape
    xn = kf.rmsnorm(x, gamma, beta, eps).astype(x.dtype)
    qkv = jnp.matmul(xn, w_qkv.astype(xn.dtype), preferred_element_type=xn.dtype)
    att = rotary_attention(qkv.reshape(b, s, 3, 6, 32), affine, freq, side, side, qk_eps).reshape(b, s, c)
    return x + jnp.matmul(att, w_out.astype(att.dtype), preferred_element_type=att.dtype), qkv, att


def tile_peaks(values, tiles):
    """Largest magnitude per 128-row tile of [rows, groups, n]: [tiles, groups]."""
    rows = values.shape[0]
    m = np.max(np.abs(values), axis=2)
    return np.max(np.pad(m, ((0, tiles * 128 - rows), (0, 0))).reshape(tiles, 128, -1), axis=1)


def check_attention_projections(model, attn_in, block_index: int, draws: int = 16):
    attn, x, w_qkv, w_out, affine, freq = attention_parts(model, attn_in, block_index)
    gamma, beta, eps, qk_eps = attn.norm.scale[...], attn.norm.bias[...], attn.norm.eps, attn.q_norm.eps
    b, s, c = x.shape
    side = int(round(s ** 0.5))
    x2 = x.reshape((-1, c))
    rows, tiles = x2.shape[0], -(-x2.shape[0] // 128)
    row_tile = np.arange(rows) // 128
    xf = np.asarray(x2, F32)
    y_ref, qkv_ref, att_ref = attention_reference(x, gamma, beta, w_qkv, w_out, affine, freq, eps, qk_eps, side)
    att2, qkv_ref = att_ref.reshape((-1, c)), qkv_ref.reshape((rows, -1))
    print(f"block {block_index} attention projections, {rows} tokens")

    # ---- QKV projection forward.
    qkv, saved = jax.jit(lambda a: kf.qkv_forward(a, gamma, beta, w_qkv, eps))(x2)
    xnq, sx = from_tiles(saved[0], 192)[:rows], np.asarray(saved[1])
    r = (1.0 / np.sqrt(np.mean(xf.astype(np.float64) ** 2, axis=1) + eps)).astype(F32)
    xn = fma(xf * r[:, None], np.asarray(gamma, F32)[None, :], np.broadcast_to(np.asarray(beta, F32), xf.shape))
    peak = np.max(np.abs(xn), axis=1)
    xnq_emu = np.rint(xn * (F32(127.0) / peak)[:, None]).astype(np.int8)
    wq_q, sq = (np.asarray(v) for v in kf.quantize_rows(w_qkv.T))
    qkv_emu = ((xnq.astype(np.int32) @ wq_q.astype(np.int32).T).astype(F32) * (sx[:, None] * sq[None, :])).astype(ml_dtypes.bfloat16)
    print(f"  qkv forward  : xn int8 {np.mean(xnq != xnq_emu) * 100:.4f}% differ (max {int(np.max(np.abs(xnq.astype(int) - xnq_emu.astype(int))))}), "
          f"scale rel err {rel_err(sx, peak / 127):.1e}; qkv vs emulation rel err {rel_err(qkv, qkv_emu):.2e}; "
          f"vs BF16 cosine {cosine(qkv, qkv_ref):.6f}, rel err {rel_err(qkv, qkv_ref):.4f}")

    # ---- Output projection forward (on the BF16 model's attended values).
    y = jax.jit(lambda a, xx: kf.out_forward(a, xx, w_out))(att2, x2)
    atf = np.asarray(att2, F32)
    apk = np.max(np.abs(atf), axis=1)
    atq = np.rint(atf * np.where(apk > 0, F32(127.0) / np.where(apk > 0, apk, 1), 0).astype(F32)[:, None]).astype(np.int8)
    sa = np.where(apk > 0, apk * F32(1.0 / 127.0), 1).astype(F32)
    wo_q, so = (np.asarray(v) for v in kf.quantize_rows(w_out.T))
    ka = (atq.astype(np.int32) @ wo_q.astype(np.int32).T).astype(np.float64)
    y_emu = (ka * (sa[:, None] * so[None, :]).astype(np.float64) + xf.astype(np.float64)).astype(F32).astype(ml_dtypes.bfloat16)
    branch = lambda v: np.asarray(v, np.float64) - xf.astype(np.float64)
    print(f"  out forward  : y vs emulation rel err {rel_err(y, y_emu):.2e}; branch vs BF16 cosine "
          f"{cosine(branch(y), branch(y_ref.reshape((-1, c)))):.6f}, rel err {rel_err(branch(y), branch(y_ref.reshape((-1, c)))):.4f}")

    # ---- Output projection backward, deterministic rounding.
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(41 + block_index), 4)
    dy = (jax.random.normal(k1, x2.shape) * jnp.exp(1.5 * jax.random.normal(k2, (rows, 1))) * 1e-3).astype(x2.dtype)
    dyf = np.asarray(dy, F32)
    datt, dwo, scratch = jax.jit(lambda d: kf.out_backward(d, att2, w_out, 0, stochastic=False))(dy)
    dyq, sdy = quant_half_up(dyf, np.max(np.abs(dyf), axis=1, keepdims=True))
    sdy = sdy[:, 0]
    wot_q, sot = (np.asarray(v) for v in kf.quantize_rows(w_out))
    datt_emu = ((dyq.astype(np.int32) @ wot_q.astype(np.int32).T).astype(F32) * (sdy[:, None] * sot[None, :])).astype(ml_dtypes.bfloat16)
    va = (atf * sdy[:, None]).astype(F32)
    pka = tile_peaks(va[:, None, :], tiles)                                   # [tiles, 1]
    atp, _ = quant_half_up2(va, pka[row_tile])
    tsa = np.where(pka > 0, pka * F32(1.0 / 16319.0), 1).astype(F32)[:, 0]
    dwo_emu = np.zeros((c, c), np.float64)
    for t in range(tiles):
        sl = slice(t * 128, min(rows, (t + 1) * 128))
        dwo_emu += (atp[sl].astype(np.int64).T @ dyq[sl].astype(np.int64)) * np.float64(tsa[t])
    wot = wot_q.astype(np.float64) * sot.astype(np.float64)[:, None]
    datt_exp, dwo_exp = dyf.astype(np.float64) @ wot.T, atf.astype(np.float64).T @ dyf.astype(np.float64)
    if rows <= 2 * kf.sm_count() * 128:
        print(f"  out backward : dy int8 {np.mean(from_tiles(scratch[0], 192)[:rows] != dyq) * 100:.4f}% differ, "
              f"attended 2 digits {np.mean(from_digits(scratch[1], 192)[:rows] != atp) * 100:.4f}% differ, "
              f"tile scales rel err {rel_err(np.asarray(scratch[2]).reshape(-1, 2)[:tiles, 1], tsa):.1e}")
    for name, got, emu, exp in (("d attended", datt, datt_emu, datt_exp), ("dW out", dwo, dwo_emu, dwo_exp)):
        print(f"  {name:11s} deterministic  : vs emulation rel err {rel_err(got, emu):.2e}; "
              f"vs float cotangents rel err {rel_err(got, exp):.4f}, cosine {cosine(got, exp):.6f}")

    # ---- QKV projection backward, deterministic rounding.
    dqkv = (jax.random.normal(k3, (rows, 576)) * jnp.exp(1.5 * jax.random.normal(k4, (rows, 1))) * 1e-3).astype(x2.dtype)
    dqf = np.asarray(dqkv, F32)
    dxn, dwq, scratch = jax.jit(lambda d: kf.qkv_backward(d, saved, w_qkv, 0, stochastic=False))(dqkv)
    vq = (dqf * sx[:, None]).astype(F32).reshape(rows, 9, 64)
    pkq = tile_peaks(vq, tiles)                                               # [tiles, 9]
    dqq, _ = quant_half_up(vq, pkq[row_tile][:, :, None])
    tq = np.where(pkq > 0, pkq * F32(1.0 / 127.0), 1).astype(F32)
    wqt_q, sqt = (np.asarray(v) for v in kf.quantize_rows(w_qkv))             # [192, 576]
    fa = np.zeros((rows, c), F32)
    for blk in range(9):
        ka = dqq[:, blk].astype(np.int32) @ wqt_q[:, blk * 64:(blk + 1) * 64].astype(np.int32).T
        fa = fma(ka.astype(F32), tq[row_tile, blk][:, None], fa)
    dxn_emu = (fa * sqt[None, :] * (F32(1.0) / sx)[:, None]).astype(ml_dtypes.bfloat16)
    dqq2 = dqq.reshape(rows, 576)
    dwq_emu = np.zeros((576, c), np.float64)
    for t in range(tiles):
        sl = slice(t * 128, min(rows, (t + 1) * 128))
        dwq_emu += (dqq2[sl].astype(np.int32).T @ xnq[sl].astype(np.int32)) * np.repeat(tq[t], 64)[:, None].astype(np.float64)
    wqt = wqt_q.astype(np.float64) * sqt.astype(np.float64)[:, None]
    dxn_exp = dqf.astype(np.float64) @ wqt.T
    dwq_exp = dqf.astype(np.float64).T @ (xnq.astype(np.float64) * sx.astype(np.float64)[:, None])
    if rows <= 2 * kf.sm_count() * 128:
        print(f"  qkv backward : dqkv int8 {np.mean(from_tiles(scratch[0], 576)[:rows] != dqq2) * 100:.4f}% differ, "
              f"tile scales rel err {rel_err(np.asarray(scratch[1]).reshape(-1, 9)[:tiles], tq):.1e}")
    for name, got, emu, exp in (("dxn", dxn, dxn_emu, dxn_exp), ("dW qkv", dwq, dwq_emu, dwq_exp)):
        print(f"  {name:11s} deterministic  : vs emulation rel err {rel_err(got, emu):.2e}; "
              f"vs float cotangents rel err {rel_err(got, exp):.4f}, cosine {cosine(got, exp):.6f}")

    # ---- Stochastic rounding: the mean over draws approaches the float-cotangent result like 1/sqrt(draws).
    run_o = jax.jit(lambda d, seed: kf.out_backward(d, att2, w_out, seed, stochastic=True)[:2])
    run_q = jax.jit(lambda d, seed: kf.qkv_backward(d, saved, w_qkv, seed, stochastic=True)[:2])
    targets = (("d attended", datt_exp), ("dW out", dwo_exp), ("dxn", dxn_exp), ("dW qkv", dwq_exp))
    sums = [np.zeros_like(t) for _, t in targets]
    line = [[] for _ in targets]
    for draw in range(1, draws + 1):
        outs = (*run_o(dy, jnp.uint32(2000 + draw)), *run_q(dqkv, jnp.uint32(3000 + draw)))
        for acc, v in zip(sums, outs):
            acc += np.asarray(v, np.float64)
        if draw in (1, 4, 16, 64):
            for i, (_, t) in enumerate(targets):
                line[i].append(f"{draw}: {rel_err(sums[i] / draw, t):.4f}")
    for (name, _), parts in zip(targets, line):
        print(f"  {name:11s} stochastic, rel err of the mean over draws -> " + "   ".join(parts))

    # ---- The whole sublayer through its custom gradients, against autodiff of the BF16 sublayer.
    params = (gamma, beta, w_qkv, w_out, affine, freq)
    cot = dy.reshape(x.shape).astype(jnp.float32)
    def loss_ref(a, *ps):
        return jnp.sum(attention_reference(a, *ps, eps, qk_eps, side)[0].astype(jnp.float32) * cot)
    ref = jax.jit(jax.grad(loss_ref, argnums=tuple(range(7))))(x, *params)
    names = ("dx", "d gamma", "d beta", "dW qkv", "dW out", "d affine", "d freq")
    for core in ("bf16", "int8"):
        def loss_int8(a, *ps):
            out = kf.attention_residual(a, *ps, side, side, jax.random.PRNGKey(5), eps=eps, qk_eps=qk_eps, core=core)
            return jnp.sum(out.astype(jnp.float32) * cot)
        y_k = jax.jit(lambda a: kf.attention_residual(a, *params, side, side, jax.random.PRNGKey(5), eps=eps, qk_eps=qk_eps, core=core))(x)
        bk, br = np.asarray(y_k, np.float64) - np.asarray(x, np.float64), np.asarray(y_ref, np.float64) - np.asarray(x, np.float64)
        got = jax.jit(jax.grad(loss_int8, argnums=tuple(range(7))))(x, *params)
        print(f"  sublayer, {core} core: forward branch cosine {cosine(bk, br):.5f}, rel err {rel_err(bk, br):.4f}")
        print("    gradient vs BF16 autodiff (cosine, norm ratio): " + "; ".join(
            f"{n} {cosine(g, r_):.4f} {np.linalg.norm(np.asarray(g, np.float64)) / np.linalg.norm(np.asarray(r_, np.float64)):.3f}"
            for n, g, r_ in zip(names, got, ref)))
        gb = np.asarray(got[0], np.float64) - np.asarray(cot, np.float64)
        rb = np.asarray(ref[0], np.float64) - np.asarray(cot, np.float64)
        print(f"    dx branch only (without the identity path): cosine {cosine(gb, rb):.4f}, norm ratio {np.linalg.norm(gb) / np.linalg.norm(rb):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--boards", type=int, default=256)
    parser.add_argument("--blocks", type=int, nargs="*", default=[0, 3])
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--parts", nargs="*", default=["ffn", "attention"], choices=["ffn", "attention"])
    args = parser.parse_args()
    config, env, model = load_model(args.checkpoint)
    obs = jnp.asarray(real_observations(config, env, model, max(args.boards, 1024))[: args.boards])
    attn_in, ffn_in, _, _ = residual_streams(model, obs)
    for block_index in args.blocks:
        if "ffn" in args.parts:
            check_ffn_forward(model, ffn_in, block_index)
            check_ffn_backward(model, ffn_in, block_index, draws=args.draws)
        if "attention" in args.parts:
            check_attention_projections(model, attn_in, block_index, draws=args.draws)


if __name__ == "__main__":
    main()
