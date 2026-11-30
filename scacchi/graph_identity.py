"""Exact within-ply transposition keys for the JAX search."""

import jax
import jax.numpy as jnp
import pgx.go
import pgx.hex


def graph_state_key(state):
    """Return comparable array leaves for one unbatched deterministic game state.

    Preserve evaluator inputs, player, terminal rewards and rule state. Canonicalize
    only representations with known PGX transition semantics. Unknown games use
    their entire state verbatim.
    """
    if type(state) is pgx.hex.State:
        # Connected components are determined by stone colors and adjacency. PGX
        # can label the same component by a different stone after a move reorder.
        state = state.replace(_x=state._x._replace(board=jnp.sign(state._x.board)))
    elif type(state) is pgx.go.State:
        # PGX appends the new position at step_count and checks the multiplicity
        # of that hash. Earlier hash pairs are an unordered multiset. Keep the
        # writable suffix in its original order and all board/observation history.
        game = state._x
        hashes = game.hash_history
        written = jnp.arange(hashes.shape[0]) < game.step_count
        order = jnp.lexsort((
            jnp.where(written, hashes[:, 1], 0),
            jnp.where(written, hashes[:, 0], 0),
            ~written,
        ))
        state = state.replace(_x=game._replace(hash_history=hashes[order]))
    return tuple(jax.tree.leaves(state))
