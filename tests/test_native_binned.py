"""The CUDA backup kernel computes the same node beliefs as the JAX backup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi import binned
from scacchi.binned_search import only_repaired
from scacchi.types import BinnedFastSearchConfig, BinnedThompsonSearchConfig, BinnedTreeSearchConfig


def _kernel_available():
    if jax.default_backend() != "gpu":
        return False
    try:
        from scacchi.native_binned._library import find_nvcc

        find_nvcc()
    except RuntimeError:
        return False
    return True


needs_kernel = pytest.mark.skipif(not _kernel_available(), reason="needs a CUDA GPU and nvcc")


def _inputs(lanes, actions, atoms, seed):
    rng = np.random.default_rng(seed)
    logits = 2.0 * rng.normal(size=(lanes, actions, atoms))
    edges = np.exp(logits - logits.max(-1, keepdims=True))
    edges /= edges.sum(-1, keepdims=True)
    invalid = rng.uniform(size=(lanes, actions)) < 0.3
    invalid[:, 0] = False
    repaired = rng.uniform(size=lanes) < 0.6
    points = np.linspace(0.0, 1.0, atoms, dtype=np.float32)
    return jnp.asarray(edges, jnp.float32), jnp.asarray(invalid), jnp.asarray(points), jnp.asarray(repaired)


def _jax_backup(edges, invalid, points, repaired):
    return only_repaired(lambda e, i: binned.weighted_sum(e, binned.best_policy(e, i), points), repaired, edges, invalid)


# Moves of Hex 7x7 to 11x11 (cells plus the swap move).
@needs_kernel
@pytest.mark.parametrize("actions", [50, 65, 82, 101, 122])
@pytest.mark.parametrize("atoms", [9, 65])
def test_kernel_matches_jax_backup(actions, atoms):
    from scacchi.native_binned import fused_backup
    from scacchi.native_binned.reference import backup64

    edges, invalid, points, repaired = _inputs(64, actions, atoms, seed=actions + atoms)
    kernel = np.asarray(jax.jit(fused_backup)(edges, invalid, points, repaired))
    expected = np.asarray(jax.jit(_jax_backup)(edges, invalid, points, repaired))

    mask = np.asarray(repaired)
    np.testing.assert_array_equal(kernel[~mask], 0.0)
    np.testing.assert_allclose(kernel[mask], expected[mask], atol=2e-6)
    np.testing.assert_allclose(kernel[mask].sum(-1), 1.0, atol=1e-5)
    for lane in np.flatnonzero(mask)[:4]:
        exact = backup64(np.asarray(edges[lane], np.float64), np.asarray(invalid[lane]), np.asarray(points))
        np.testing.assert_allclose(kernel[lane], exact, atol=1e-6)


@needs_kernel
def test_kernel_inside_a_while_loop():
    from scacchi.native_binned import fused_backup

    edges, invalid, points, repaired = _inputs(32, 50, 9, seed=0)

    def run(backup):
        def body(state):
            step, total = state
            return step + 1, total + backup(edges, invalid, points, repaired & (jnp.arange(32) >= step))

        return jax.lax.while_loop(lambda s: s[0] < 3, body, (0, jnp.zeros((32, 9))))[1]

    np.testing.assert_allclose(jax.jit(lambda: run(fused_backup))(), jax.jit(lambda: run(_jax_backup))(), atol=6e-6)


def test_search_kind_values():
    assert BinnedThompsonSearchConfig().kind == "graph"
    assert BinnedThompsonSearchConfig(kind="tree", tree=BinnedTreeSearchConfig(backup_kernel="cuda")).tree.backup_kernel == "cuda"
    with pytest.raises(ValueError, match="backup_kernel"):
        BinnedTreeSearchConfig(backup_kernel="triton")
    with pytest.raises(ValueError, match="backup_kernel"):
        BinnedTreeSearchConfig(backup_kernel="auto")


def test_a_search_that_cannot_run_is_an_error_not_another_search(monkeypatch):
    """Each search states what it needs from the game and the machine; nothing falls back."""
    import scacchi.binned_search as binned_search
    from scacchi.envs import make_env

    hex7, hex13, c4 = make_env("hex", 7), make_env("hex", 13), make_env("connect_four", None)
    cuda_tree = BinnedThompsonSearchConfig(kind="tree", tree=BinnedTreeSearchConfig(backup_kernel="cuda"))
    fused, fast = BinnedThompsonSearchConfig(kind="fused"), BinnedThompsonSearchConfig(kind="fast")

    monkeypatch.setattr(binned_search, "_kernels_available", lambda: True)
    for config in (BinnedThompsonSearchConfig(), BinnedThompsonSearchConfig(kind="tree"), cuda_tree, fused, fast):
        binned_search.check_binned_search(hex7, config)
    binned_search.check_binned_search(c4, cuda_tree)
    binned_search.check_binned_search(hex13, BinnedThompsonSearchConfig(kind="tree"))
    for config in (fused, fast):
        with pytest.raises(ValueError, match="Hex only"):
            binned_search.check_binned_search(c4, config)
    for config in (cuda_tree, fused, fast):
        with pytest.raises(ValueError, match="at most 128 moves"):   # Hex 13 has 169
            binned_search.check_binned_search(hex13, config)

    reuse = BinnedThompsonSearchConfig(kind="fast", fast=BinnedFastSearchConfig(subtree_reuse=True))
    binned_search.check_binned_search(hex7, reuse, stateful=True)
    with pytest.raises(ValueError, match="subtree_reuse=true needs self-play"):
        binned_search.check_binned_search(hex7, reuse)

    monkeypatch.setattr(binned_search, "_kernels_available", lambda: False)
    binned_search.check_binned_search(hex7, BinnedThompsonSearchConfig())
    binned_search.check_binned_search(hex7, BinnedThompsonSearchConfig(kind="tree"))
    for config in (cuda_tree, fused, fast):
        with pytest.raises(ValueError, match="needs a CUDA GPU"):
            binned_search.check_binned_search(hex7, config)
