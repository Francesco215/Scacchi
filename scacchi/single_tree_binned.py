"""Parallel lattice convolution for the single-tree binned belief backup."""

import jax
import jax.numpy as jnp

from . import binned


def weighted_sum(probs: jax.Array, policy: jax.Array, points: jax.Array, *, lattice: int = 129) -> jax.Array:
    """Multiply zero-padded lattice laws in Fourier space and saturate once.

    With nonnegative increments, saturating at the final cell after each
    addition equals saturating after the full sum. An action of weight w
    reaches at most ceil(w * (lattice - 1)). Since the weights sum to one,
    (lattice - 1) + actions bounds the maximum sum, including rounding each
    action up. Zero padding to this bound prevents circular wraparound.
    """
    dtype = jnp.result_type(probs, jnp.float32)
    points = jnp.asarray(points, dtype)
    actions, atoms = probs.shape[-2:]
    fft_size = 1 << (lattice - 1 + actions).bit_length()
    position = policy.astype(dtype)[..., None] * points * (lattice - 1)
    lower = jnp.floor(position).astype(jnp.int32)
    fraction = position - lower
    # Several atoms of a small-weight action can land in the same cell. A
    # reduction over atoms avoids unordered floating-point scatter-adds.
    cell = jnp.arange(lattice)
    lower_bin = jnp.minimum(lower, lattice - 1)[..., None] == cell
    upper_bin = jnp.minimum(lower + 1, lattice - 1)[..., None] == cell
    atom_splats = lower_bin * (1 - fraction)[..., None] + upper_bin * fraction[..., None]
    laws = jnp.sum(probs.astype(dtype)[..., None] * atom_splats, axis=-2)
    spectra = jnp.fft.rfft(laws, n=fft_size)
    full = jnp.fft.irfft(jnp.prod(spectra, axis=-2), n=fft_size)
    tail = jnp.sum(full[..., lattice - 1:], axis=-1, keepdims=True)
    saturated = jnp.concatenate((full[..., :lattice - 1], tail), axis=-1)

    fine = jnp.linspace(0.0, 1.0, lattice, dtype=dtype)
    upper = jnp.clip(jnp.searchsorted(points, fine, side="right"), 1, atoms - 1)
    part = jnp.clip((fine - points[upper - 1]) / (points[upper] - points[upper - 1]), 0.0, 1.0)
    onto = (
        jax.nn.one_hot(upper - 1, atoms, dtype=dtype) * (1 - part)[:, None]
        + jax.nn.one_hot(upper, atoms, dtype=dtype) * part[:, None]
    )
    # Roundoff in the inverse transform can put a few ulps below zero.
    result = jnp.maximum(jnp.sum(saturated[..., None] * onto, axis=-2), 0.0)
    return result / jnp.maximum(jnp.sum(result, axis=-1, keepdims=True), jnp.finfo(dtype).tiny)


def backup(probs: jax.Array, invalid: jax.Array, points: jax.Array) -> jax.Array:
    """Back up complete action rows using the original full tie quadrature."""
    return weighted_sum(probs, binned.best_policy(probs, invalid), points)
