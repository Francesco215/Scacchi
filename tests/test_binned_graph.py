"""Independent exact expectations for binned search on a converging game graph."""

from types import SimpleNamespace

from flax import nnx, struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi import binned, binned_graph
from scacchi.binned_graph import graph_search
from scacchi.dirichlet_mctx.native_targets import TARGET_CATEGORICAL, TARGET_PAD
from scacchi.play import make_selfplay
from scacchi.play_search import EvaluatorOutput, make_search_player
from scacchi.types import (ActionCommitmentConfig, ActionCommitmentType, BinnedGraphSearchConfig, BinnedThompsonSearchConfig,
                           QSupervisionConfig, SearchConfig, SearchKind, SelfplayConfig)


@struct.dataclass
class Position:
    observation: jax.Array
    current_player: jax.Array
    legal_action_mask: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    history: jax.Array


class Diamond:
    """0 -> {1, 2} -> 3 -> 4. Positions 1 and 3 have player 1 to move."""

    num_actions = 2

    def __init__(self, *, terminal=False, remember=False):
        self.terminal = terminal
        self.remember = remember

    def init(self, key):
        return self.position(jnp.int32(0), jnp.int32(0))

    def position(self, node, history):
        solved = self.terminal & (node >= 4)
        return Position(
            observation=node[None], current_player=((node == 1) | (node == 3)).astype(jnp.int32),
            legal_action_mask=jnp.stack((~solved, node == 0)),
            rewards=jnp.where(solved, jnp.array([1., -1.]), jnp.zeros((2,))),
            terminated=solved, truncated=jnp.bool_(False), history=history,
        )

    def step(self, state, action, key=None):
        node = state.observation[0]
        history = jnp.where(self.remember & (node == 0), action, state.history)
        successor = jnp.where(node == 0, 1 + action, jnp.where(node <= 2, 3, 4 + history))
        return self.position(successor, history)


def evaluator(obs):
    # Both parents initially see the middle atom at 3. The first expansion of
    # its only move changes the shared value to an endpoint. When history is
    # retained, otherwise identical observations at 3 have opposite successors.
    node = obs[..., 0]
    atom = jnp.where(node == 4, 0, jnp.where(node == 5, 2, 1))
    value = jax.nn.one_hot(atom, 3)
    priors = jnp.broadcast_to(jnp.array([0., 1., 0.]), node.shape + (2, 3))
    return EvaluatorOutput(logits=jnp.zeros(node.shape + (2,)), alpha_v=value,
                           alpha_q=priors, support=jnp.array([0., .5, 1.]))


class Model(nnx.Module):
    def __call__(self, observations, *, train=False):
        return evaluator(observations)


def batch(*states):
    return jax.tree.map(lambda *rows: jnp.stack(rows), *states)


def search(env, states, *, budget, width=2):
    @jax.jit
    def run(states, key):
        return graph_search(env, evaluator, states, key, num_simulations=budget, width=width, max_depth=3)
    return jax.device_get(run(states, jax.random.PRNGKey(713)))


@pytest.mark.parametrize('width,budget', [(2, 9), (8, 5)])
def test_one_shared_leaf_repair_reaches_both_parents_without_counting_both_paths(width, budget):
    env = Diamond()
    root = env.init(None)
    # Wave 1 makes L and R. Wave 2 links their distinct edges to one shared
    # node. Wave 3 expands S->U down one path, changing both parents' values.
    result = search(env, batch(root), budget=budget, width=width)
    tree = result.tree
    np.testing.assert_array_equal(result.num_nodes, [5])
    np.testing.assert_array_equal(result.num_edges, [5])
    l, r = tree.children_index[0, 0]
    assert l != r
    s = tree.children_index[0, l, 0]
    assert s == tree.children_index[0, r, 0]
    u = tree.children_index[0, s, 0]
    np.testing.assert_array_equal(result.node_depth[0, [0, l, r, s, u]], [0, 1, 1, 2, 3])
    assert len({0, int(l), int(r), int(s), int(u)}) == 5
    high, low = np.array([0., 0., 1.]), np.array([1., 0., 0.])
    np.testing.assert_allclose(tree.node_value_alpha[0, [l, r, s, u]], [high, low, high, low], atol=2e-6)
    np.testing.assert_allclose(tree.edge_alpha[0, [l, r], 0], [high, low], atol=2e-6)
    np.testing.assert_allclose(result.summary().alpha[0], [low, low], atol=2e-6)
    np.testing.assert_allclose(result.summary().value_alpha[0], low, atol=2e-6)

    # Exactly one of the two incoming edges to S is traversed a second time.
    through = result.edge_visits[0, [l, r], 0]
    np.testing.assert_array_equal(np.sort(through), [1, 2])
    np.testing.assert_array_equal(result.edge_visits[0, 0], through + 1)
    np.testing.assert_array_equal(result.summary().visit_counts[0], through + 1)
    assert result.edge_visits[0, s, 0] == 1
    np.testing.assert_array_equal(result.edge_visits[0, [l, r, s], 1], [0, 0, 0])


def test_hidden_rule_history_prevents_aliasing_under_hash_collisions(monkeypatch):
    monkeypatch.setattr(binned_graph, '_state_hash', lambda keys, depth: jnp.zeros_like(depth, dtype=jnp.uint32))
    env = Diamond(remember=True)
    result = search(env, batch(env.init(None)), budget=6)
    tree = result.tree
    left, right = tree.children_index[0, 0]
    s_left, s_right = tree.children_index[0, [left, right], 0]
    assert s_left != s_right
    np.testing.assert_array_equal(tree.embeddings.observation[0, [s_left, s_right], 0], [3, 3])
    np.testing.assert_array_equal(tree.embeddings.history[0, [s_left, s_right]], [0, 1])
    np.testing.assert_array_equal(result.num_nodes, [7])
    np.testing.assert_array_equal(result.num_edges, [6])
    np.testing.assert_allclose(result.summary().alpha[0], [[1., 0., 0.], [0., 0., 1.]], atol=2e-6)


def test_shared_terminal_proof_reaches_off_path_incoming_edge_and_batches_are_independent():
    env = Diamond(terminal=True)
    root = env.init(None)
    terminal = env.position(jnp.int32(4), jnp.int32(0))
    graph = search(env, batch(root, terminal), budget=10)
    tree = graph.tree
    left, right = tree.children_index[0, 0]
    shared = tree.children_index[0, left, 0]
    assert tree.children_index[0, right, 0] == shared
    np.testing.assert_array_equal(graph.num_nodes, [5, 1])
    np.testing.assert_array_equal(graph.num_edges, [5, 0])
    np.testing.assert_array_equal(tree.node_categorical_outcome[0, [0, left, right, shared]], [1, 0, 1, 0])
    np.testing.assert_array_equal(tree.edge_categorical_outcome[0, [left, right], 0], [0, 1])
    np.testing.assert_array_equal(tree.node_payload[0, [0, left, right, shared]], [3, 2, 2, 1])
    summary = graph.summary()
    np.testing.assert_array_equal(summary.v_categorical_outcome, [1, 1])
    np.testing.assert_array_equal(summary.v_categorical_distance, [3, 0])
    np.testing.assert_array_equal(summary.q_categorical_outcome[0], [1, 1])
    np.testing.assert_array_equal(summary.q_categorical_distance[0], [3, 3])
    assert not graph.edge_visits[1].any()


def test_public_graph_player_and_batched_selfplay_emit_shared_proof_training_targets():
    env = Diamond(terminal=True)
    cfg = SearchConfig(kind=SearchKind.binned_thompson, binned_thompson=BinnedThompsonSearchConfig(
        kind='graph', graph=BinnedGraphSearchConfig(width=2), num_simulations=5, max_depth=3))
    commit = ActionCommitmentConfig(kind=ActionCommitmentType.search_action)
    player = make_search_player(env, Model(), cfg, commit)
    root = env.init(None)
    starts = batch(root, env.step(root, jnp.int32(0)))
    prediction = jax.jit(player)(starts, jax.random.PRNGKey(3)).posterior
    np.testing.assert_allclose(prediction.prediction.policy, [[.5, .5], [1., 0.]])
    np.testing.assert_array_equal(prediction.metadata.v_target_outcome, [1, 0])
    np.testing.assert_array_equal(prediction.metadata.v_target_distance, [3, 2])
    np.testing.assert_array_equal(prediction.metadata.q_target_kind,
                                  [[TARGET_CATEGORICAL, TARGET_CATEGORICAL], [TARGET_CATEGORICAL, TARGET_PAD]])

    config = SimpleNamespace(selfplay=SelfplayConfig(batch_size=2, max_num_steps=1, search=cfg,
                                                    action_commitment=commit, persistent_envs=False),
                             training=SimpleNamespace(losses=SimpleNamespace(q_supervision=QSupervisionConfig())))
    samples = make_selfplay(env, config)(Model(), jax.random.PRNGKey(33))
    np.testing.assert_array_equal(samples.posterior.metadata.v_target_distance, np.full((2, 1), 3))
    np.testing.assert_array_equal(samples.posterior.metadata.q_target_outcome, np.ones((2, 1, 2)))
    np.testing.assert_allclose(samples.posterior.prediction.policy, np.full((2, 1, 2), .5))


def test_graph_prior_only_readout_and_empty_budget():
    env = Diamond()
    graph = search(env, batch(env.init(None)), budget=0)
    np.testing.assert_array_equal(graph.num_nodes, [1])
    np.testing.assert_array_equal(graph.num_edges, [0])
    np.testing.assert_array_equal(graph.summary().visit_counts, [[0, 0]])
    np.testing.assert_allclose(graph.summary().alpha[0], [[0., 1., 0.], [0., 1., 0.]])


@pytest.mark.parametrize('width', [1, 2])
def test_multimodal_diamond_matches_a_full_recursive_unfold_with_no_cache(width):
    class Fork(Diamond):
        def position(self, node, history):
            state = super().position(node, history)
            return state.replace(legal_action_mask=jnp.stack((jnp.bool_(True), (node == 0) | (node == 3))))

        def step(self, state, action, key=None):
            child = super().step(state, action)
            code = jnp.where(state.observation[0] == 3, 4 + action, child.observation[0])
            return self.position(code, child.history)

    env = Fork()
    # Both leaves below the shared state carry uncertainty. Projection and
    # convolution at S and at the root therefore change distribution shape.
    prior_values = jnp.array([[.2, .5, .3], [.1, .8, .1], [.7, .2, .1],
                              [.15, .3, .55], [.51, .06, .43], [.1, .25, .65]])

    def predict(obs):
        return evaluator(obs)._replace(alpha_v=prior_values[obs[..., 0]])

    @jax.jit
    def local_backup(edges, mask):
        return binned.weighted_sum(edges, binned.best_policy(edges, mask), jnp.array([0., .5, 1.]))

    # Unfold both histories recursively; the reference never looks up a tree
    # index or reuses S. Compare its value at *every* visited path to the cache.
    def unfold(state, depth):
        pred = predict(state.observation)
        if depth == 3:
            return [(int(state.observation[0]), np.asarray(pred.alpha_v))]
        edges = np.array(pred.alpha_q)
        descendants = []
        for action in np.flatnonzero(state.legal_action_mask):
            child = env.step(state, jnp.int32(action))
            branch = unfold(child, depth + 1)
            value = branch[0][1]
            edges[action] = value if state.current_player == child.current_player else value[::-1]
            descendants.extend(branch)
        value = np.asarray(local_backup(edges, ~state.legal_action_mask))
        return [(int(state.observation[0]), value), *descendants]

    root = env.init(None)
    graph = jax.jit(lambda states, key: graph_search(env, predict, states, key, width=width,
                    num_simulations=6, max_depth=3))(batch(root), jax.random.PRNGKey(73))
    np.testing.assert_array_equal(graph.num_edges, [6])
    np.testing.assert_array_equal(graph.num_nodes, [6])
    stored = dict(zip(np.asarray(graph.tree.embeddings.observation[0, :6, 0]),
                      np.asarray(graph.tree.node_value_alpha[0, :6]), strict=True))
    oracle = unfold(root, 0)
    assert [code for code, _ in oracle].count(3) == 2
    for code, value in oracle:
        np.testing.assert_allclose(stored[code], value, atol=2e-6, rtol=2e-6)


def test_equal_position_at_different_search_depth_cannot_create_a_cycle():
    class Pass(Diamond):
        def init(self, key):
            return super().init(key).replace(legal_action_mask=jnp.array([True, False]))

        def step(self, state, action, key=None):
            return state

    env = Pass()
    graph = search(env, batch(env.init(None)), budget=7, width=4)
    np.testing.assert_array_equal(graph.num_nodes, [4])
    np.testing.assert_array_equal(graph.num_edges, [3])
    node = 0
    for depth in range(4):
        assert graph.node_depth[0, node] == depth
        node = graph.tree.children_index[0, node, 0]
    assert node == -1


@pytest.mark.parametrize('width', [1, 7])
def test_network_receives_each_canonical_position_once_even_under_collisions(monkeypatch, width):
    monkeypatch.setattr(binned_graph, '_state_hash', lambda keys, depth: jnp.zeros_like(depth, dtype=jnp.uint32))
    env = Diamond()
    observations = []

    def record(batch_obs):
        observations.extend(np.asarray(batch_obs)[..., 0].tolist())

    def counted(obs):
        jax.debug.callback(record, obs)
        return evaluator(obs)

    @jax.jit
    def run(state, key):
        return graph_search(env, counted, state, key, num_simulations=7, max_depth=3, width=width)

    graph = jax.block_until_ready(run(batch(env.init(None)), jax.random.PRNGKey(14)))
    jax.effects_barrier()
    np.testing.assert_array_equal(graph.num_nodes, [5])
    np.testing.assert_array_equal(graph.num_edges, [5])
    assert sorted(observations) == [0, 1, 2, 3, 4]


def test_matched_tree_control_gives_each_incoming_edge_a_separate_node():
    env = Diamond()
    state = batch(env.init(None))
    graph = jax.jit(lambda root, key: graph_search(
        env, evaluator, root, key, num_simulations=6, width=2, max_depth=3,
        merge_transpositions=False,
    ))(state, jax.random.PRNGKey(713))
    left, right = graph.tree.children_index[0, 0]
    assert graph.tree.children_index[0, left, 0] != graph.tree.children_index[0, right, 0]
    np.testing.assert_array_equal(graph.num_nodes, graph.num_edges + 1)
