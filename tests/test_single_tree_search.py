"""Validate the one-board wave scheduler against independent tree and belief oracles."""

import functools
import itertools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi import binned_search
from scacchi.dirichlet_mctx import RootFnOutput
from scacchi.dirichlet_mctx.search import search as serial_search
from scacchi.dirichlet_q_search import make_dirichlet_expand_fn
from scacchi.play_search import EvaluatorOutput
from scacchi.single_tree_search import single_tree_search


class State(NamedTuple):
    observation: jax.Array
    current_player: jax.Array
    terminated: jax.Array
    rewards: jax.Array
    legal_action_mask: jax.Array
    depth: jax.Array


class Game:
    """Forced first move, then three moves per node. Move 2 retains the turn."""

    num_actions = 3

    def __init__(self, terminal_depth):
        self.terminal_depth = terminal_depth

    def root(self):
        return State(jnp.array([0]), jnp.array([0]), jnp.array([self.terminal_depth == 0]),
                     jnp.array([[1., -1.]]), jnp.array([[False, True, False]]), jnp.array([0]))

    def step(self, parent, action):
        depth = parent.depth + 1
        code = 3 * parent.observation + 1 + action
        player = jnp.where(action == 2, parent.current_player, 1 - parent.current_player)
        return State(code, player, depth == self.terminal_depth, jnp.array([1., -1.]),
                     jnp.ones((3,), dtype=bool), depth)


def evaluator(observation):
    def masses(offset):
        weights = 1. + (observation[..., None] * jnp.array([2, 7, 11]) + offset) % 13
        return weights / jnp.sum(weights, axis=-1, keepdims=True)

    q = jnp.stack([masses(i) for i in (0, 3, 7)], axis=-2)
    return EvaluatorOutput(logits=jnp.zeros_like(q[..., 0]), alpha_v=masses(5), alpha_q=q,
                           support=jnp.linspace(0., 1., 3))


def wave_tree(env, *, budget, width, max_depth=None):
    run = jax.jit(lambda state, key: single_tree_search(env, evaluator, state, key,
                  num_simulations=budget, width=width, max_depth=max_depth, kernel='xla'))
    return run(env.root(), jax.random.PRNGKey(171))


@pytest.mark.parametrize('terminal_depth', [2, 99])
def test_width_one_agrees_with_existing_thompson_search(terminal_depth):
    env = Game(terminal_depth)
    budget = 8
    state = env.root()
    pred = evaluator(state.observation)
    root = RootFnOutput(prior_logits=pred.logits, value=pred.alpha_v, action_values=pred.alpha_q,
                        embedding=state, terminal_outcome=jnp.full((1,), -1, dtype=jnp.int8),
                        to_play=state.current_player)
    run = functools.partial(serial_search, (), root=root,
                            recurrent_fn=make_dirichlet_expand_fn(env, evaluator, num_outcomes=2),
                            action_selection_fn=binned_search.action_selection,
                            posterior_update=functools.partial(binned_search.update_posterior, points=pred.support),
                            num_simulations=budget, invalid_actions=~state.legal_action_mask, num_outcomes=2)
    # The oracle runs independently of the CUDA loop lowering under test.
    with jax.default_device(jax.local_devices(backend='cpu')[0]):
        expected = jax.jit(run)(jax.random.PRNGKey(171))
    actual = wave_tree(env, budget=budget, width=1)
    for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if lhs.dtype.kind == 'f':
            np.testing.assert_allclose(lhs, rhs, atol=2e-6, rtol=2e-6)
        else:
            np.testing.assert_array_equal(lhs, rhs)


def belief_backup(edges, legal):
    """Enumerate all joint categorical draws and convolve masses on the backup lattice."""
    actions = np.flatnonzero(legal)
    atoms = edges.shape[-1]
    policy = np.zeros(len(actions))
    for draw in itertools.product(range(atoms), repeat=len(actions)):
        best = np.array(draw) == max(draw)
        policy += np.prod(edges[actions, draw]) * best / sum(best)
    points = np.linspace(0., 1., atoms)
    partial = np.ones(1)
    for edge, weight in zip(edges[actions], policy):
        index = np.clip(128 * points * weight, 0, 128)
        low = np.floor(index).astype(int)
        law = np.zeros(129)
        np.add.at(law, low, edge * (1 - (index - low)))
        np.add.at(law, np.minimum(low + 1, 128), edge * (index - low))
        merged = np.convolve(partial, law)
        partial = merged[:129].copy()
        partial[-1] += sum(merged[129:])
    index = np.linspace(0., atoms - 1., 129)
    low = np.floor(index).astype(int)
    result = np.zeros(atoms)
    np.add.at(result, low, partial * (1 - (index - low)))
    np.add.at(result, np.minimum(low + 1, atoms - 1), partial * (index - low))
    return result / result.sum()


def assert_full_tree(tree, env):
    """Recompute every reachable node from its actual environment state and raw network priors."""
    tree = jax.device_get(jax.tree.map(lambda x: x[0], tree))
    reached = set()

    def visit(node, state):
        assert node not in reached
        reached.add(node)
        assert tree.node_to_play[node] == state.current_player
        assert tree.embeddings.observation[node] == state.observation
        np.testing.assert_array_equal(tree.invalid_actions[node], ~state.legal_action_mask)
        prediction = evaluator(state.observation)
        value = np.array(prediction.alpha_v)
        edges = np.array(prediction.alpha_q)
        np.testing.assert_allclose(tree.node_value_priors[node], value)
        legal = np.asarray(state.legal_action_mask)
        children = tree.children_index[node]
        total = 0
        wins, losses = [], []
        for action, child in enumerate(children):
            if child < 0:
                assert tree.edge_payload[node, action] == 0
                assert tree.edge_categorical_outcome[node, action] == -1
                np.testing.assert_allclose(tree.edge_alpha[node, action], edges[action])
                continue
            assert legal[action] and tree.parents[child] == node
            child_state = env.step(state, action)
            count, outcome, distance, belief = visit(child, child_state)
            total += 1 + count
            if child_state.current_player != state.current_player:
                belief = belief[::-1]
                if outcome >= 0:
                    outcome = 1 - outcome
            assert tree.edge_categorical_outcome[node, action] == outcome
            if outcome >= 0:
                assert tree.edge_payload[node, action] == distance + 1
                (wins if outcome else losses).append(distance + 1)
                edges[action] = np.eye(len(belief))[outcome * (len(belief) - 1)]
            else:
                assert tree.edge_payload[node, action] == count + 1
                np.testing.assert_allclose(tree.edge_alpha[node, action], belief, atol=2e-6, rtol=2e-6)
                edges[action] = belief
        outcome, distance = -1, -1
        if state.terminated:
            assert total == 0
            outcome, distance = int(state.rewards[state.current_player] > 0), 0
        elif wins:
            outcome, distance = 1, min(wins)
        elif losses and len(losses) == sum(legal):
            outcome, distance = 0, max(losses)
        if total:
            value = belief_backup(edges, legal)
        assert tree.node_categorical_outcome[node] == outcome
        assert tree.node_payload[node] == (distance if outcome >= 0 else total)
        np.testing.assert_allclose(tree.node_value_alpha[node], value, atol=2e-6, rtol=2e-6)
        return total, outcome, distance, value

    total, outcome, distance, _ = visit(0, jax.tree.map(lambda x: x[0], env.root()))
    assert reached == {0, *np.flatnonzero(tree.parents >= 0)}
    return total, outcome, distance


@pytest.mark.parametrize('terminal_depth,max_depth,budget,width,expected', [
    (99, 5, 13, 4, (13, -1, -1)),   # multiple waves, shared parent, partial final batch
    (99, 2, 12, 5, (4, -1, -1)),    # exhausted frontier under cutoff, unique edges only
    (2, 5, 12, 5, (4, 1, 2)),        # three simultaneous losses prove a shared node and root
    (0, 3, 4, 4, (0, 1, 0)),         # solved root with otherwise legal actions
    (99, 3, 0, 4, (0, -1, -1)),     # no simulations
])
def test_waves_match_postorder_rebuild(terminal_depth, max_depth, budget, width, expected):
    env = Game(terminal_depth)
    tree = wave_tree(env, budget=budget, width=width, max_depth=max_depth)
    assert assert_full_tree(tree, env) == expected


def test_reservation_capacity_for_competing_paths():
    # Exhaust all legal proposals, both redistribution orders, and positive or
    # zero sibling capacity at up to two parents. The third lane may have stopped
    # early at a shallower leaf; it must not consume either parent's capacity.
    from scacchi.single_tree_search import _allocate

    cases = []
    for nodes in ((0, 0, 0), (0, 0, 1)):
        for walking in ((True, True, True), (True, True, False)):
            for rows in itertools.product(itertools.product(range(4), repeat=2), repeat=max(nodes) + 1):
                for proposed in itertools.product(range(2), repeat=3):
                    legal = all(rows[n][a] > 0 for n, a, live in zip(nodes, proposed, walking) if live)
                    enough = all(sum(rows[n]) >= sum(live for i, live in zip(nodes, walking) if i == n) for n in nodes)
                    if legal and enough:
                        for order in ((0, 1), (1, 0)):
                            cases.append((nodes, proposed, walking, [rows[n] for n in nodes], order))

    nodes, proposed, walking, capacities, orders = map(np.asarray, zip(*cases))
    actual = np.asarray(jax.jit(jax.vmap(_allocate))(nodes, proposed, walking, capacities, orders))
    for node in range(2):
        group = (nodes == node) & walking
        row = np.argmax(group, axis=1)
        capacity = capacities[np.arange(len(cases)), row]
        for action in range(2):
            assigned = np.sum(group & (actual == action), axis=1)
            requested = np.sum(group & (proposed == action), axis=1)
            np.testing.assert_array_less(assigned, capacity[:, action] + 1)
            np.testing.assert_array_less(np.minimum(requested, capacity[:, action]) - 1, assigned)


@pytest.mark.parametrize("kernel", ["xla", pytest.param("cuda", marks=pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="the CUDA backup needs a GPU"))])
def test_width_one_never_proves_a_shallow_hex8_opening(kernel):
    # Regress a singleton CUDA WHILE capture that reported a win in one move
    # with only four stones per player. This invariant also holds on CPU, and
    # with either backup.
    from scacchi.envs import make_env

    env = make_env('hex', 8)
    root = env.init(jax.random.PRNGKey(2))
    for action in (0, 1, 2, 3, 4, 5, 6, 7):
        root = env.step(root, jnp.int32(action))
    state = jax.tree.map(lambda array: array[None], root)

    def flat_evaluator(obs):
        n = obs.shape[0]
        belief = jnp.full((n, 3), 1 / 3.)
        return EvaluatorOutput(logits=jnp.zeros((n, env.num_actions)), alpha_v=belief,
                               alpha_q=jnp.broadcast_to(belief[:, None], (n, env.num_actions, 3)),
                               support=jnp.linspace(0., 1., 3))

    @jax.jit
    def run(st, key):
        tree = single_tree_search(env, flat_evaluator, st, key, num_simulations=8, max_depth=2, width=1, kernel=kernel)
        return tree.parents, tree.node_categorical_outcome[:, 0]

    for seed in (0, 2, 5):
        parents, outcome = run(state, jax.random.PRNGKey(seed))
        assert np.count_nonzero(np.asarray(parents) >= 0) == 8
        assert int(outcome[0]) == -1
