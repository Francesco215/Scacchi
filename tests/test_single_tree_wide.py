"""Regression checks for sparse routing and dirty repair in very wide search waves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi.dirichlet_mctx import RootFnOutput
from scacchi.dirichlet_mctx.tree import instantiate_tree_from_root
from scacchi.single_tree_search import _allocate, _repair_packed


@pytest.mark.parametrize("width", [64, 257, 2048])
def test_sorted_routing_matches_ordered_serial_reservations(width):
    rng = np.random.default_rng(41)
    group = rng.integers(0, 7, width, dtype=np.int32)
    walking = rng.random(width) > 0.13
    actions = 11
    order = rng.permutation(actions).astype(np.int32)
    # Large, noncontiguous IDs catch implementations that allocate a row per node ID.
    nodes = 900_000_000 + 3 * group
    proposed = rng.choice(actions, width, p=[0.55] + [0.045] * 10).astype(np.int32)
    expected = proposed.copy()
    capacities = np.zeros((7, actions), np.int32)
    for node, limits in enumerate(capacities):
        local = np.flatnonzero(walking & (group == node))
        # Exactly enough capacity and many identical proposals.
        for action in rng.integers(0, actions, len(local)):
            limits[action] += 1
        spare = limits.copy()
        overflow = []
        for lane in local:
            action = proposed[lane]
            if spare[action] > 0:
                spare[action] -= 1
            else:
                overflow.append(lane)
        expected[overflow] = np.repeat(order, spare[order])
    actual = jax.jit(_allocate)(nodes, proposed, walking, capacities[group], order)
    np.testing.assert_array_equal(actual, expected)


def test_packed_repair_large_and_sparse_layers():
    # Every parent has one fresh, unresolved child. The one legal move makes
    # the local belief exactly that child's point mass. Unscheduled parents
    # have distinct old values so even a stray masked write is visible.
    parent_count = 290
    nodes = 2 * parent_count
    prior = jnp.array([[0., 1., 0.]])
    root = RootFnOutput(prior_logits=jnp.zeros((1, 1)), value=prior, action_values=prior[:, None],
                        embedding=jnp.zeros(1), terminal_outcome=jnp.array([-1], dtype=jnp.int8),
                        to_play=jnp.zeros(1, dtype=jnp.int32))
    tree = jax.tree.map(lambda x: x[0], instantiate_tree_from_root(root, nodes - 1, jnp.array([[False]])))
    parents = jnp.arange(parent_count, dtype=jnp.int32)
    beliefs = jnp.broadcast_to(prior, (nodes, 3)).at[parent_count:].set(
        jax.nn.one_hot(parents % 3, 3)
    )
    tree = tree.replace(
        children_index=tree.children_index.at[parents, 0].set(parents + parent_count),
        invalid_actions=jnp.zeros_like(tree.invalid_actions), node_value_alpha=beliefs,
        edge_alpha=jnp.broadcast_to(prior, (nodes, 1, 3)),
    )
    counts = jnp.zeros(nodes, dtype=jnp.int32)
    frontier = jnp.ones_like(counts)
    rng = np.random.default_rng(51)
    # A non-multiple of the tile size exercises the last partially filled tile.
    requests = rng.permutation(np.tile(np.arange(parent_count), 2)).astype(np.int32)

    @jax.jit
    def run(here):
        return _repair_packed(tree, requests, here, counts, frontier, jnp.linspace(0, 1, 3), "xla")

    for dirty in (0, 1, 7, 31, 84, 290):
        updated, new_counts, new_frontier = run(requests < dirty)
        want_count = np.arange(nodes) < dirty
        np.testing.assert_array_equal(new_counts, want_count)
        np.testing.assert_array_equal(new_frontier, frontier)
        np.testing.assert_array_equal(updated.edge_payload[:, 0], want_count)
        expected = np.array(beliefs)
        expected[:dirty] = np.array(beliefs[parent_count:parent_count + dirty])
        np.testing.assert_allclose(updated.node_value_alpha, expected, atol=1e-6)


def test_partial_wave_evaluates_only_the_selected_prefix():
    from scacchi.single_tree_search import _evaluate_frontier

    def expand(_, key, actions, states):
        del key
        # Record the actual neural batch shape inside the traced branch.
        batch_size = jnp.full(actions.shape, actions.shape[0])
        return (states["obs"] + actions[:, None], batch_size), {"flag": states["flag"]}

    actions = jnp.arange(10) % 3
    states = {"obs": (jnp.arange(20) + 1).reshape(10, 2), "flag": jnp.ones(10, dtype=bool)}
    run = jax.jit(lambda live: _evaluate_frontier(expand, jax.random.key(11), actions, states, live, 3))
    for live, batch_size in ((3, 4), (4, 4), (5, 10), (10, 10)):
        (value, traced_batch), stub = run(live)
        active = np.arange(10) < batch_size
        np.testing.assert_array_equal(traced_batch, active * batch_size)
        np.testing.assert_array_equal(value, np.where(active[:, None], states["obs"] + actions[:, None], 0))
        np.testing.assert_array_equal(stub["flag"], active)
