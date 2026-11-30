"""The Fourier backup must reproduce the saturated lattice law used by binned search."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi import binned, single_tree_binned


def _serial_lattice(probs, weights, points, lattice):
    """Independent float64 oracle: saturate after every ordinary polynomial product."""
    points = points.astype(np.float64)
    partial = np.zeros(lattice)
    partial[0] = 1.0
    for hist, weight in zip(probs, weights, strict=True):
        position = float(weight) * points * (lattice - 1)
        lower = np.floor(position).astype(int)
        fraction = position - lower
        law = np.zeros(lattice)
        np.add.at(law, np.minimum(lower, lattice - 1), hist * (1 - fraction))
        np.add.at(law, np.minimum(lower + 1, lattice - 1), hist * fraction)
        product = np.convolve(partial, law)
        partial = product[:lattice].copy()
        partial[-1] += product[lattice:].sum()
    fine = np.linspace(0.0, 1.0, lattice)
    upper = np.clip(np.searchsorted(points, fine, side="right"), 1, len(points) - 1)
    part = (fine - points[upper - 1]) / (points[upper] - points[upper - 1])
    out = np.zeros(len(points))
    np.add.at(out, upper - 1, partial * (1 - part))
    np.add.at(out, upper, partial * part)
    return out / out.sum() if out.sum() else out


@pytest.mark.parametrize(("actions", "atoms", "lattice"), [(5, 17, 33), (82, 9, 129), (128, 9, 129)])
def test_fft_matches_saturated_serial_convolution(actions, atoms, lattice):
    rng = np.random.default_rng(309)
    points = np.linspace(0, 1, atoms, dtype=np.float32)
    probs = rng.dirichlet(np.full(atoms, 0.4), size=(6, actions)).astype(np.float32)
    weights = rng.dirichlet(np.full(actions, 0.3), size=6).astype(np.float32)
    # Independent stochastic rounding of many high-valued edges creates true mass above the last cell.
    probs[0] = np.eye(atoms, dtype=np.float32)[-1]
    weights[0] = 1 / actions
    probs[1] = np.eye(atoms, dtype=np.float32)[0]
    weights[2] = 0
    weights[2, 0] = 1
    weights[3] = 0
    weights[4] = np.nextafter(np.float32(1 / actions), np.float32(1))
    expected = np.stack([_serial_lattice(p, w, points, lattice) for p, w in zip(probs, weights, strict=True)])
    got = jax.jit(lambda h, w: single_tree_binned.weighted_sum(h, w, points, lattice=lattice))(probs, weights)
    assert np.all(np.asarray(got) >= 0)
    np.testing.assert_allclose(np.sum(got, axis=-1), 1, atol=3e-7)
    np.testing.assert_allclose(got, expected, rtol=0, atol=3e-6)


def test_fft_backup_keeps_full_tie_quadrature_and_mask():
    rng = np.random.default_rng(5)
    probs = rng.dirichlet(np.full(9, 0.2), size=(2, 2, 82)).astype(np.float32)
    invalid = rng.random((2, 2, 82)) < 0.4
    invalid[0, 0] = True
    invalid[0, 1] = True
    invalid[0, 1, 0] = False
    probs[1, 0] = np.eye(9, dtype=np.float32)[[0, -1] * 41]
    points = jnp.linspace(0, 1, 9)
    reference = jax.jit(lambda h, m: binned.weighted_sum(h, binned.best_policy(h, m), points))
    actual = jax.jit(lambda h, m: single_tree_binned.backup(h, m, points))
    np.testing.assert_allclose(actual(probs, invalid), reference(probs, invalid), rtol=0, atol=3e-6)
