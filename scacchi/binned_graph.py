"""Layered graph search for deterministic games with binned Thompson beliefs."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import binned
from .dirichlet_mctx import RootFnOutput
from .dirichlet_mctx.outcomes import align_categorical_outcome
from .dirichlet_mctx.tree import Tree, instantiate_tree_from_root
from .dirichlet_q_search import terminal_outcome_from_reward
from .graph_identity import graph_state_key
from .single_tree_search import _allocate, _capacities, _publish_rows, _repair_rows, _run_ranks


class BinnedGraph(NamedTuple):
    """One DAG per batch row. Tree.parents records only first discovery.

    children_index contains every link, including aliases. The unresolved
    payload on an edge is its local traversal count; solved payloads are
    proof distances. edge_visits retains traffic for both kinds of edge.
    """
    tree: Tree
    edge_visits: jax.Array
    node_depth: jax.Array
    num_nodes: jax.Array
    num_edges: jax.Array

    def summary(self):
        return self.tree.summary()


class _State(NamedTuple):
    graph: BinnedGraph
    frontier: jax.Array
    slots: jax.Array
    keys: tuple
    senders: jax.Array
    receivers: jax.Array


def _state_hash(keys, depth):
    """Cheap bucket choice only. Equality of every original key leaf is checked on hits."""
    h = depth.astype(jnp.uint32) + jnp.uint32(0x9e3779b9)
    for item in keys:
        v = item.reshape(*h.shape, -1).astype(jnp.uint32)
        i = jnp.arange(1, v.shape[-1] + 1, dtype=jnp.uint32)
        h = (h ^ jnp.sum(v * (i * jnp.uint32(0x85ebca6b) + 1), axis=-1, dtype=jnp.uint32)) * jnp.uint32(0x01000193)
    return h ^ (h >> 16)


def _intern(state, keys, depth, live):
    """Probe all candidates in parallel; ties on an empty slot go to its first lane.

    Temporary handles N+lane denote this wave's representatives, so a duplicate
    can compare the winner's exact key before either prediction is installed.
    Replace temporary handles with densely allocated node IDs before returning.
    """
    graph, slots = state.graph, state.slots
    batch, width = live.shape
    board = jnp.arange(batch, dtype=jnp.int32)[:, None]
    lane = jnp.arange(width, dtype=jnp.int32)[None, :]
    capacity = graph.node_depth.shape[1]
    bins = slots.shape[1]
    bucket = (_state_hash(keys, depth) & (bins - 1)).astype(jnp.int32)

    def probe(carry):
        slots, pos, pending, handle = carry
        free = pending & (slots[board, pos] < 0)
        nominee = jnp.full_like(slots, width).at[board, jnp.where(free, pos, bins)].min(lane, mode="drop")
        wins = free & (nominee[board, pos] == lane)
        slots = slots.at[board, jnp.where(wins, pos, bins)].set(capacity + lane, mode="drop")
        found = slots[board, pos]

        def exact_matches(_):
            fresh = found >= capacity
            old_id = jnp.clip(found, 0, capacity - 1)
            new_lane = jnp.clip(found - capacity, 0, width - 1)
            equal = jnp.where(fresh, depth[board, new_lane], graph.node_depth[board, old_id]) == depth
            for old, new in zip(state.keys, keys, strict=True):
                shape = fresh.shape + (1,) * (new.ndim - 2)
                other = jnp.where(fresh.reshape(shape), new[board, new_lane], old[board, old_id])
                equal &= jnp.all((other == new).reshape(batch, width, -1), axis=-1)
            return equal

        # New slot owners never need an equality check. This also lets a
        # non-reflexive custom key (e.g. NaN) represent its own node.
        hit = wins | (pending & jax.lax.cond(
            jnp.any(pending & ~wins), exact_matches, lambda _: jnp.zeros_like(pending), None
        ))
        pending = pending & ~hit
        return slots, jnp.where(pending, (pos + 1) % bins, pos), pending, jnp.where(hit, found, handle)

    slots, pos, _, handle = jax.lax.while_loop(
        lambda carry: jnp.any(carry[2]), probe, (slots, bucket, live, jnp.zeros_like(bucket))
    )
    novel = live & (handle == capacity + lane)
    assigned = graph.num_nodes[:, None] + jnp.cumsum(novel, axis=1, dtype=jnp.int32) - 1
    slots = slots.at[board, jnp.where(novel, pos, bins)].set(assigned, mode="drop")
    node = jnp.where(handle < capacity, handle, assigned[board, jnp.clip(handle - capacity, 0, width - 1)])
    write_at = jnp.where(novel, node, capacity)
    stored = tuple(old.at[board, write_at].set(new, mode="drop") for old, new in zip(state.keys, keys, strict=True))
    return node, novel, slots, stored


def _route_one(tree, frontier, visits, keys, order, quota):
    """A merged group may exceed its new node's capacity; withdraw those lanes."""
    width = keys.shape[0]
    lane = jnp.arange(width, dtype=jnp.int32)
    initial = lane < jnp.minimum(quota, frontier[0])
    zero = jnp.zeros(width, jnp.int32)

    def walk(visits, account, sign):
        def descend(carry):
            nodes, actions, walking, valid, keys, visits = carry
            if width > 1:
                group, perm = jax.lax.sort_key_val(jnp.where(walking, nodes, tree.parents.size), lane)
                first = jnp.concatenate((jnp.array([True]), group[1:] != group[:-1]))
                rank = zero.at[perm].set(_run_ranks(first))
                admitted = walking & (rank < frontier[nodes])
                valid &= ~walking | admitted
            else:
                admitted = walking
            split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
            caps = _capacities(tree, nodes, frontier)
            proposed = jax.vmap(binned.sample_action)(split[:, 1], tree.edge_alpha[nodes], caps <= 0)
            chosen = _allocate(nodes, proposed, admitted, caps, order)
            child = tree.children_index[nodes, chosen]
            visits = visits.at[nodes, chosen].add(sign * (admitted & account).astype(jnp.int32))
            continuing = admitted & (child >= 0)
            return (jnp.where(continuing, child, nodes), jnp.where(admitted, chosen, actions), continuing,
                    valid, split[:, 0], visits)

        nodes, actions, _, valid, _, visits = jax.lax.while_loop(
            lambda c: jnp.any(c[2]), descend, (zero, zero, initial, initial, keys, visits)
        )
        return nodes, actions, valid, visits

    nodes, actions, valid, visits = walk(visits, initial, 1)
    if width > 1:
        withdrawn = initial & ~valid
        # Replaying identical frozen choices avoids storing W × max_depth paths.
        visits = jax.lax.cond(jnp.any(withdrawn), lambda v: walk(v, withdrawn, -1)[-1], lambda v: v, visits)
    return nodes, actions, valid, visits


def _evaluate_new(evaluate, observation, novel, root_prediction):
    """Evaluate each miss exactly once, across the combined board/leaf batch.

    Decompose the packed dynamic prefix into static powers of two. There is
    one call for a full power-of-two batch and zero calls for an all-hit wave.
    """
    batch, width = novel.shape
    size = batch * width
    count = jnp.sum(novel, dtype=jnp.int32)
    packed = jnp.nonzero(novel.reshape(-1), size=size, fill_value=0)[0]
    obs = observation.reshape(size, *observation.shape[2:])
    v = jnp.zeros((size, *root_prediction.alpha_v.shape[1:]), root_prediction.alpha_v.dtype)
    q = jnp.zeros((size, *root_prediction.alpha_q.shape[1:]), root_prediction.alpha_q.dtype)

    def block(n, start, outputs):
        ix = jax.lax.dynamic_slice_in_dim(packed, start, n)
        pred = evaluate(obs[ix])
        return outputs[0].at[ix].set(pred.alpha_v), outputs[1].at[ix].set(pred.alpha_q)

    def partial(_):
        start = jnp.int32(0)
        outputs = (v, q)
        for bit in reversed(range(size.bit_length())):
            n = 1 << bit
            if n == size:
                continue
            used = (count & n) != 0
            outputs = jax.lax.cond(used, lambda data: block(n, start, data), lambda data: data, outputs)
            start += jnp.where(used, n, 0)
        return outputs

    def full(_):
        pred = evaluate(obs)
        return pred.alpha_v, pred.alpha_q

    v, q = jax.lax.cond(count == size, full, partial, None)
    return v.reshape(batch, width, *v.shape[1:]), q.reshape(batch, width, *q.shape[1:])


def _repair(graph, frontier, senders, receivers, parents, live, points, width):
    """Gather the full reverse closure via the sparse arc list in absolute depth order."""
    tree = graph.tree
    batch, capacity = graph.node_depth.shape
    board = jnp.arange(batch, dtype=jnp.int32)[:, None]
    changed = jnp.where(live, parents, capacity)
    dirty = jnp.zeros_like(graph.node_depth, dtype=bool).at[board, changed].set(True, mode="drop")
    deepest = jnp.max(jnp.where(live, graph.node_depth[board, parents], 0))
    # A singleton selection normally has one dirty row per level. Aliases may
    # add arbitrarily many other parents, so process the entire packed prefix.
    tile = min(width, 64, capacity)

    def repair_board(tree, frontier, edge_visits, nodes, active):
        rows = _repair_rows(tree, nodes, active, frontier, points, "xla", edge_visits=edge_visits, compact=True)
        # Different incoming paths can reach the same frontier. This count is
        # an upper bound for routing, and a wave can use at most width slots.
        rows = rows._replace(frontier=jnp.minimum(rows.frontier, width))
        tree, _, frontier = _publish_rows(tree, nodes, active, None, frontier, rows)
        return tree, frontier

    def layer(carry):
        level, dirty, tree, frontier = carry
        here = dirty & (graph.node_depth == level)
        per_board = jnp.sum(here, axis=1, dtype=jnp.int32)
        ids = jax.vmap(lambda mask: jnp.nonzero(mask, size=capacity, fill_value=0)[0])(here)
        if capacity % tile:
            ids = jnp.pad(ids, ((0, 0), (0, tile - capacity % tile)))

        def chunk(i, state):
            tree, frontier = state
            start = i * tile
            nodes = jax.lax.dynamic_slice_in_dim(ids, start, tile, axis=1)
            active = start + jnp.arange(tile, dtype=jnp.int32) < per_board[:, None]

            return jax.vmap(repair_board)(tree, frontier, graph.edge_visits, nodes, active)

        tree, frontier = jax.lax.fori_loop(0, (jnp.max(per_board) + tile - 1) // tile, chunk, (tree, frontier))
        incoming = (senders >= 0) & here[board, jnp.maximum(receivers, 0)]
        dirty = dirty.at[board, jnp.where(incoming, senders, capacity)].set(True, mode="drop")
        return level - 1, dirty, tree, frontier

    _, _, tree, frontier = jax.lax.while_loop(lambda c: c[0] >= 0, layer, (deepest, dirty, tree, frontier))
    return graph._replace(tree=tree), frontier


def graph_search(env, evaluator, state, key, *, num_simulations, width=1, max_depth=None, prediction=None,
                 merge_transpositions=True):
    """Run deterministic, binary-outcome binned search with a fresh-edge budget per board.

    Width is the maximum number of leaf candidates per board per wave. All
    accepted incoming links are installed, including links to known states.
    Cache misses across the board batch are packed for the evaluator. Evaluator
    outputs must be deterministic per board and independent of batch size.
    """
    if num_simulations < 0 or width < 1:
        raise ValueError("num_simulations must be nonnegative and width positive")
    if num_simulations and max_depth is not None and max_depth < 1:
        raise ValueError("max_depth must be positive when requesting expansions")
    if state.current_player.ndim != 1 or not state.current_player.shape[0]:
        raise ValueError("graph_search expects one or more boards with a leading batch axis")
    max_depth = num_simulations if max_depth is None else max_depth
    width = min(width, max(num_simulations, 1))
    batch = state.current_player.size
    board = jnp.arange(batch, dtype=jnp.int32)[:, None]
    capacity = num_simulations + 1
    pred = evaluator(state.observation) if prediction is None else prediction
    if pred.alpha_v is None or pred.alpha_q is None or pred.support is None:
        raise ValueError("graph_search requires binned V and Q heads and support points")
    reward = state.rewards[jnp.arange(batch, dtype=jnp.int32), state.current_player]
    root = RootFnOutput(
        prior_logits=pred.logits, value=pred.alpha_v, action_values=pred.alpha_q, embedding=state,
        to_play=state.current_player,
        terminal_outcome=jnp.where(state.terminated, terminal_outcome_from_reward(reward, 2), jnp.int8(-1)),
    )
    tree = instantiate_tree_from_root(root, num_simulations, ~state.legal_action_mask)
    graph = BinnedGraph(
        tree=tree, edge_visits=jnp.zeros_like(tree.edge_payload),
        node_depth=jnp.full_like(tree.parents, -1).at[:, 0].set(0),
        num_nodes=jnp.ones(batch, jnp.int32), num_edges=jnp.zeros(batch, jnp.int32),
    )
    if not num_simulations:
        return graph
    fr = jnp.zeros_like(tree.parents).at[:, 0].set(
        jnp.minimum(width, jnp.where(state.terminated, 0, jnp.sum(state.legal_action_mask, axis=-1, dtype=jnp.int32)))
    )
    root_keys = jax.vmap(graph_state_key)(state)
    if not merge_transpositions:
        root_keys += (jnp.zeros(batch, jnp.int32),)
    key_table = tuple(jnp.zeros((batch, capacity, *leaf.shape[1:]), leaf.dtype).at[:, 0].set(leaf) for leaf in root_keys)
    bins = 1 << (2 * capacity - 1).bit_length()
    root_bucket = (_state_hash(root_keys, graph.node_depth[:, 0]) & (bins - 1)).astype(jnp.int32)
    slots = jnp.full((batch, bins), -1, jnp.int32).at[jnp.arange(batch, dtype=jnp.int32), root_bucket].set(0)
    empty = jnp.full((batch, num_simulations), -1, jnp.int32)
    initial = _State(graph, fr, slots, key_table, empty, empty)

    def wave(carry):
        state, key = carry
        graph = state.graph
        tree = graph.tree
        key, choose_key, _, _ = jax.random.split(key, 4)
        keys = jax.random.split(choose_key, batch * width)
        keys = keys.reshape(batch, width, *keys.shape[1:])
        order_keys = jax.random.split(jax.random.fold_in(choose_key, width), batch)
        order = jax.vmap(lambda k: jax.random.permutation(k, jnp.arange(tree.num_actions, dtype=jnp.int32)))(order_keys)
        parents, actions, live, visits = jax.vmap(_route_one)(
            tree, state.frontier, graph.edge_visits, keys, order, num_simulations - graph.num_edges
        )
        # Only step legal candidates, even in stopped batch rows.
        first = jnp.argmax(live.reshape(-1))
        source = jnp.where(live, board, first // width)
        parents = jnp.where(live, parents, parents.reshape(-1)[first])
        actions = jnp.where(live, actions, actions.reshape(-1)[first])

        def gather(table):
            return table[source, parents].reshape(batch * width, *table.shape[2:])

        old = jax.tree.map(gather, tree.embeddings)
        children = jax.vmap(env.step)(old, actions.reshape(-1))
        children = jax.tree.map(lambda x: x.reshape(batch, width, *x.shape[1:]), children)
        depth = graph.node_depth[board, parents] + 1
        keys = jax.vmap(jax.vmap(graph_state_key))(children)
        if not merge_transpositions:
            # Matched tree control: each newly linked edge gets its own node while
            # using the same routing, lookup, network and repair implementation.
            keys += (graph.num_edges[:, None] + jnp.cumsum(live, axis=1, dtype=jnp.int32),)
        node, novel, slots, key_table = _intern(state, keys, depth, live)
        v, q = _evaluate_new(evaluator, children.observation, novel, pred)
        new_at = jnp.where(novel, node, capacity)
        linked_at = jnp.where(live, parents, capacity)

        def install(table, values):
            return table.at[board, new_at].set(values.astype(table.dtype), mode="drop")

        player = old.current_player.reshape(batch, width)
        rew = jnp.take_along_axis(children.rewards, player[..., None], axis=-1)[..., 0]
        outcome = align_categorical_outcome(terminal_outcome_from_reward(rew, 2), player, children.current_player, 2)
        outcome = jnp.where(children.terminated, outcome, jnp.int8(-1))
        tree = tree.replace(
            parents=install(tree.parents, parents),
            children_index=tree.children_index.at[board, linked_at, actions].set(node, mode="drop"),
            node_to_play=install(tree.node_to_play, children.current_player),
            node_categorical_outcome=install(tree.node_categorical_outcome, outcome),
            invalid_actions=install(tree.invalid_actions, ~children.legal_action_mask),
            node_value_priors=install(tree.node_value_priors, v), node_value_alpha=install(tree.node_value_alpha, v),
            edge_alpha=install(tree.edge_alpha, q), embeddings=jax.tree.map(install, tree.embeddings, children),
        )
        graph = graph._replace(tree=tree, edge_visits=visits, node_depth=install(graph.node_depth, depth),
                               num_nodes=graph.num_nodes + jnp.sum(novel, axis=1, dtype=jnp.int32),
                               num_edges=graph.num_edges + jnp.sum(live, axis=1, dtype=jnp.int32))
        arc = state.graph.num_edges[:, None] + jnp.cumsum(live, axis=1, dtype=jnp.int32) - 1
        arc = jnp.where(live, arc, num_simulations)
        senders = state.senders.at[board, arc].set(parents, mode="drop")
        receivers = state.receivers.at[board, arc].set(node, mode="drop")
        expandable = ~children.terminated & (depth < max_depth)
        frontier = install(state.frontier, jnp.minimum(width, jnp.where(
            expandable, jnp.sum(children.legal_action_mask, axis=-1, dtype=jnp.int32), 0
        )))
        graph, frontier = _repair(graph, frontier, senders, receivers, parents, live, pred.support, width)
        return _State(graph, frontier, slots, key_table, senders, receivers), key

    end, _ = jax.lax.while_loop(
        lambda c: jnp.any((c[0].graph.num_edges < num_simulations) & (c[0].frontier[:, 0] > 0)),
        wave, (initial, key),
    )
    return end.graph
