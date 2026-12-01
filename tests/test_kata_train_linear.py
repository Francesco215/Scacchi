import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from scacchi.native_binned.kata_tf_train_linear import training_linear


requires_sm120 = pytest.mark.skipif(
    getattr(jax.devices()[0], "compute_capability", None) != "12.0",
    reason="NVFP4 and MXFP8 training requires SM120",
)


def _reference(x, mode, activation):
    block = 16 if mode == "nvfp4" else 32
    v = x.reshape(x.shape[0], -1, block)
    amax = np.abs(v).max(axis=-1, keepdims=True)
    if mode == "mxfp8":
        scale = np.exp2(np.ceil(np.log2(np.maximum(amax / 448, 2.0 ** -126))))
        return ((v / scale).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale).reshape(x.shape)
    peak = amax.max(axis=1, keepdims=True) if activation else np.max(amax)
    outer = np.where(peak > 0, peak / (448 * (4 if activation else 6)), 1.0)
    scaled = v / outer

    def candidate(divisor):
        scale = np.clip(amax / (outer * divisor), 1 / 512, 448)
        scale = scale.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        q = np.clip(scaled / scale, -6, 6).astype(ml_dtypes.float4_e2m1fn)
        return q.astype(np.float32) * scale * outer

    q = candidate(6)
    if activation:
        alternate = candidate(4)
        q = np.where(np.sum((alternate - v) ** 2, axis=-1, keepdims=True) <
                     np.sum((q - v) ** 2, axis=-1, keepdims=True), alternate, q)
    return q.reshape(x.shape)


def _relative_error(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


@requires_sm120
@pytest.mark.parametrize("mode,rows,cols,outputs", [("nvfp4", 1053, 32, 96), ("mxfp8", 81, 64, 64)])
def test_projection_and_mean_vjp_match_forward_operands(mode, rows, cols, outputs):
    # 1053 tokens exercise split-K and its zero-padded tail. Widths of 32/96
    # exercise the partial second half of the packing kernel's 64-column tile.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    weight = (rng.normal(size=(cols, outputs)) / np.sqrt(cols)).astype(np.float32)
    grad = rng.normal(size=(rows, outputs)).astype(np.float32)
    x[:4] = 0
    weight[0] = 0
    qx = _reference(x, mode, activation=True)
    qw = _reference(weight.T, mode, activation=False).T
    reference = (qx @ qw, grad @ qw.T, qx.T @ grad)

    @jax.jit
    def step(key, x, weight, grad):
        out, pullback = jax.vjp(lambda a, b: training_linear(a, b, key, mode), x, weight)
        return out, *pullback(grad)

    samples = [tuple(map(np.asarray, step(jax.random.key(i), x, weight, grad))) for i in range(24)]
    replay = step(jax.random.key(0), x, weight, grad)
    for first, repeated in zip(samples[0], replay, strict=True):
        np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(samples[0][0], samples[1][0])
    # Independent jitter changes gradients, and its seed average approaches
    # the straight-through derivative of the quantized forward operands.
    assert not np.array_equal(samples[0][1], samples[1][1])
    assert not np.array_equal(samples[0][2], samples[1][2])
    assert _relative_error(samples[0][0], reference[0]) < 0.012
    for index in (1, 2):
        mean = np.mean([s[index] for s in samples], axis=0)
        assert _relative_error(mean, reference[index]) < 0.018


def test_projection_rejects_unaligned_channels_before_launch():
    with pytest.raises(ValueError, match="multiples of 32"):
        training_linear(jnp.ones((2, 17)), jnp.ones((17, 32)), jax.random.key(0))


def test_empty_board_batch_has_zero_weight_gradient():
    x, w = jnp.ones((0, 81, 32)), jnp.ones((32, 64))
    def project(w):
        return training_linear(x, w, jax.random.key(0))
    y, back = jax.vjp(project, w)
    assert y.shape == (0, 81, 64)
    np.testing.assert_array_equal(back(jnp.ones_like(y))[0], jnp.zeros_like(w))


@requires_sm120
@pytest.mark.parametrize("rows,cols,outputs,dtype", [(1053, 32, 96, jnp.float32), (81, 64, 192, jnp.bfloat16)])
def test_signed_int8_training_vjp(rows, cols, outputs, dtype):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    w = rng.normal(size=(cols, outputs)).astype(np.float32) / np.sqrt(np.float32(cols))
    dy = rng.normal(size=(rows, outputs)).astype(np.float32)
    # Non-square matrices, uneven row magnitudes, zero channels and partial
    # token chunks catch scale/orientation errors hidden by uniform inputs.
    x *= np.geomspace(0.02, 30, rows, dtype=np.float32)[:, None]
    w *= np.geomspace(0.05, 8, outputs, dtype=np.float32)
    x[0] = 0
    w[:, 0] = 0
    dy[3] = 0
    x = jnp.asarray(x, dtype)
    dy = jnp.asarray(dy, dtype)

    @jax.jit
    def step(x, w, dy, key):
        y, back = jax.vjp(lambda a, b: training_linear(a, b, key, "int8"), x, w)
        return y, *back(dy)

    def dequantize(v):
        scale = np.max(np.abs(v), axis=-1, keepdims=True) / 127
        scale = np.where(scale == 0, 1, scale)
        return np.rint(v / scale).clip(-127, 127) * scale

    xa, dya = (np.asarray(a, dtype=np.float32) for a in (x, dy))
    xq, wq = dequantize(xa), dequantize(w.T).T
    refs = (xq @ wq, dya @ wq.T, xq.T @ dya)
    dense = (xa @ w, dya @ w.T, xa.T @ dya)
    def run(i):
        return tuple(np.asarray(v, dtype=np.float32) for v in step(x, w, dy, jax.random.key(i)))
    samples = [run(i) for i in range(12)]
    replay = run(0)
    for i in range(3):
        np.testing.assert_array_equal(samples[0][i], replay[i])
        assert np.isfinite(samples[0][i]).all()
        assert _relative_error(samples[0][i], dense[i]) < 0.028
    np.testing.assert_array_equal(samples[0][0], samples[1][0])
    # Two RTN implementations can disagree by one code at an exact rounding tie.
    assert _relative_error(samples[0][0], refs[0]) < 0.003
    for i in (1, 2):
        assert not np.array_equal(samples[0][i], samples[1][i])
        assert _relative_error(np.mean([s[i] for s in samples], axis=0), refs[i]) < 0.012


@requires_sm120
@pytest.mark.parametrize("rows, outputs", [(81, 192), (95, 576), (1053, 1024)])
def test_signed_dual_gradient_pack_is_exact_at_tails(rows, outputs):
    from scacchi.native_binned.kata_tf_train_linear import _int8_grad_operands, _int8_pack

    rng = np.random.default_rng(214)
    grad = rng.normal(size=(rows, outputs)).astype(np.float32)
    grad[::4] = 0
    grad[:, ::7] = 0
    xs = rng.uniform(0, 5, size=rows).astype(np.float32)
    ws = rng.uniform(0, 2, size=outputs).astype(np.float32)
    xs[::5] = 0
    ws[::3] = 0
    seeds = jnp.array([328016, 9217], jnp.uint32)

    @jax.jit
    def compare(grad, xs, ws, seeds):
        dual = _int8_grad_operands(grad, xs, ws, seeds)
        dx, dx_scale = _int8_pack(grad, ws, seeds[0], 1)
        dw, dw_scale = _int8_pack(grad, xs, seeds[1], 2)
        separate = (dx, dx_scale, dw, dw_scale)
        return [jnp.array_equal(a, b) for a, b in zip(dual, separate, strict=True)]

    assert all(compare(jnp.asarray(grad, jnp.bfloat16), xs, ws, seeds))


@requires_sm120
def test_switchback_keeps_dense_weight_gradient():
    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.normal(size=(81, 192)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(192, 64)), jnp.float32)
    grad = jnp.asarray(rng.normal(size=(81, 64)), jnp.bfloat16)

    @jax.jit
    def compare(x, weight, grad):
        out, backward = jax.vjp(lambda a, b: training_linear(a, b, None, "int8_switchback"), x, weight)
        dx, dw = backward(grad)
        signed_forward = training_linear(x, weight, jax.random.key(0), "int8")
        dense_dw = jnp.matmul(x.T, grad, preferred_element_type=jnp.float32)
        return jnp.array_equal(out, signed_forward), dx, dw, dense_dw

    same_forward, dx, dw, dense_dw = compare(x, weight, grad)
    assert same_forward
    assert _relative_error(dx, np.asarray(grad, np.float32) @ np.asarray(weight.T)) < 0.025
    np.testing.assert_allclose(dw, dense_dw, rtol=1e-6, atol=1e-5)
