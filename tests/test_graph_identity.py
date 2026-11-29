import jax
import jax.numpy as jnp
import numpy as np

from scacchi.envs import make_env
from scacchi.graph_identity import graph_state_key


def same_key(left, right):
    return all(np.array_equal(a, b) for a, b in zip(graph_state_key(left), graph_state_key(right), strict=True))


def after(env, root, moves):
    state = root
    for action in moves:
        state = env.step(state, jnp.int32(action))
    return state


def test_hex_transposition_has_one_key_even_when_chain_labels_differ():
    env = make_env("hex", 3)
    root = env.init(jax.random.key(7))
    left, right = (after(env, root, line) for line in ([0, 8, 1], [1, 8, 0]))
    assert not np.array_equal(left._x.board, right._x.board)
    assert same_key(left, right)
    for action in np.flatnonzero(left.legal_action_mask):
        assert same_key(after(env, left, [action]), after(env, right, [action]))


def test_go_preserves_observation_history_and_superko_even_on_the_same_board():
    env = make_env("go", 9)
    root = env.init(jax.random.key(7))
    left, right = (after(env, root, line) for line in ([0, 40, 8], [8, 40, 0]))
    np.testing.assert_array_equal(left._x.board, right._x.board)
    assert not np.array_equal(left.observation, right.observation)
    assert not same_key(left, right)

    next_state = after(env, left, [18])
    # Inject the successor's historical hash. The same legal move now loses by
    # positional superko even though the two roots look identical to the net.
    hashes = left._x.hash_history
    next_hash = next_state._x.hash_history[left._x.step_count]
    prior_occurrence = left.replace(_x=left._x._replace(hash_history=hashes.at[0].set(next_hash)))
    assert not same_key(left, prior_occurrence)
    assert not bool(next_state.terminated)
    assert bool(after(env, prior_occurrence, [18])._x.is_psk)

    # Only the order of hashes already written changes here.
    permuted = left.replace(_x=left._x._replace(hash_history=hashes.at[:2].set(hashes[:2][::-1])))
    assert same_key(left, permuted)
    assert same_key(next_state, after(env, permuted, [18]))
