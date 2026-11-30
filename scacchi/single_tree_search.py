"""Batched leaf inference and level-by-level repair within one binned search tree."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import binned
from .binned_search import only_repaired, resolve_search_kernel
from .dirichlet_mctx import RootFnOutput
from .dirichlet_mctx.outcomes import align_categorical_outcome, align_outcome
from .dirichlet_mctx.tree import Tree, instantiate_tree_from_root
from .dirichlet_q_search import make_dirichlet_expand_fn, terminal_outcome_from_reward


def _capacities(tree, nodes, frontier):
    """Each fresh legal edge offers one slot; an expanded edge offers its child's frontier."""
    child = tree.children_index[nodes]
    available = jnp.where(child >= 0, frontier[jnp.maximum(child, 0)], 1)
    return jnp.where(tree.invalid_actions[nodes] | (tree.edge_categorical_outcome[nodes] >= 0), 0, available)


def _run_ranks(starts):
    """Zero-based rank in each adjacent run, including its first row."""
    lanes = jnp.arange(starts.size, dtype=jnp.int32)
    return lanes - jax.lax.cummax(jnp.where(starts, lanes, 0))


def _allocate_wide(nodes, proposed, walking, capacities, order):
    """Group requests by a stable sort; scratch grows with lanes × actions."""
    width = nodes.shape[0]
    lanes = jnp.arange(width, dtype=jnp.int32)
    inactive = jnp.iinfo(nodes.dtype).max
    # Stability keeps original lane order within each parent/action pair.
    node, action, lane = jax.lax.sort(
        (jnp.where(walking, nodes, inactive), proposed, lanes), num_keys=2, is_stable=True
    )
    first_parent = jnp.concatenate((jnp.array([True]), node[1:] != node[:-1]))
    first_action = first_parent | jnp.concatenate((jnp.array([True]), action[1:] != action[:-1]))
    rank = _run_ranks(first_action)
    limit = capacities[lane, action]
    rejected = (node != inactive) & (rank >= limit)
    overflow = jnp.zeros(width, dtype=bool).at[lane].set(rejected)

    def redistribute(_):
        group = jnp.cumsum(first_parent, dtype=jnp.int32) - 1
        original_group = jnp.zeros_like(group).at[lane].set(group)
        # Only the last proposal for each group/action writes its accepted count.
        last = jnp.concatenate((first_action[1:], jnp.array([True]))) & (node != inactive)
        kept = jnp.zeros_like(capacities).at[jnp.where(last, group, width), action].set(
            jnp.minimum(rank + 1, limit), mode="drop"
        )
        spare = capacities - kept[original_group]
        cumulative = jnp.cumsum(spare[:, order], axis=1)
        # This second stable sort counts earlier overflowing lanes at the same
        # parent, independent of the action those lanes originally requested.
        overflow_group, overflow_lane = jax.lax.sort_key_val(jnp.where(overflow, original_group, width), lanes)
        starts = jnp.concatenate((jnp.array([True]), overflow_group[1:] != overflow_group[:-1]))
        overflow_rank = jnp.zeros_like(rank).at[overflow_lane].set(_run_ranks(starts))
        replacement = order[jnp.argmax(cumulative > overflow_rank[:, None], axis=1)]
        return jnp.where(overflow, replacement, proposed)

    return jax.lax.cond(jnp.any(overflow), redistribute, lambda _: proposed, operand=None)


def _allocate(nodes, proposed, walking, capacities, order):
    """Honor Thompson requests up to capacity and give overflows distinct spare slots."""
    width = nodes.shape[0]
    if width == 1:
        return proposed
    if width >= 64:
        return _allocate_wide(nodes, proposed, walking, capacities, order)
    lanes = jnp.arange(width)
    group = (nodes[:, None] == nodes) & walking[None, :]
    earlier = lanes[None, :] < lanes[:, None]
    same_action = proposed[:, None] == proposed
    rank = jnp.sum(group & earlier & same_action, axis=1)
    overflow = walking & (rank >= capacities[lanes, proposed])

    def redistribute(_):
        kept = walking & ~overflow

        def count_kept(members):
            return jnp.zeros(capacities.shape[1], dtype=jnp.int32).at[proposed].add(
                (members & kept).astype(jnp.int32)
            )

        spare = capacities - jax.vmap(count_kept)(group)
        cumulative = jnp.cumsum(spare[:, order], axis=1)
        overflow_rank = jnp.sum(group & earlier & overflow, axis=1)
        replacement = order[jnp.argmax(cumulative > overflow_rank[:, None], axis=1)]
        return jnp.where(overflow, replacement, proposed)

    return jax.lax.cond(jnp.any(overflow), redistribute, lambda _: proposed, operand=None)


def _select(tree, frontier, key, live, width, quota):
    """Descend one frozen tree. Each node receives at most its frontier capacity in lanes."""
    lanes = jnp.arange(width)
    keys = jax.random.split(key, quota)
    if width > quota:
        keys = jnp.concatenate((keys, jax.random.fold_in(key, width)[None]), axis=0)
    # Shared random sibling order resolves excess demand without systematic board-index bias.
    order = jax.random.permutation(jax.random.fold_in(key, width), tree.num_actions)
    zeros = jnp.zeros(width, dtype=jnp.int32)

    def descend(carry):
        nodes, actions, walking, keys = carry
        split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        capacities = _capacities(tree, nodes, frontier)
        proposed = jax.vmap(binned.sample_action)(
            split[:, 1], tree.edge_alpha[nodes], capacities <= 0
        )
        chosen = _allocate(nodes, proposed, walking, capacities, order)
        child = tree.children_index[nodes, chosen]
        continuing = walking & (child >= 0)
        return jnp.where(continuing, child, nodes), jnp.where(walking, chosen, actions), continuing, split[:, 0]

    parents, actions, _, _ = jax.lax.while_loop(
        lambda carry: jnp.any(carry[2]), descend, (zeros, zeros, lanes < live, keys)
    )
    return parents, actions


def _evaluate_frontier(expand, key, actions, states, live_count, num_actions):
    """Use a smaller evaluation batch when a wide wave only fills one root's worth of slots."""
    width = actions.shape[0]
    small = 1 << (num_actions - 1).bit_length()
    if width <= small:
        return expand((), key, actions, states)

    def small_batch(_):
        prefix = jax.tree.map(lambda array: array[:small], states)
        result = expand((), key, actions[:small], prefix)
        # Only the live prefix is published. Supply shape-compatible dummy rows
        # for the scatter without running the network on them.
        return jax.tree.map(
            lambda array: jnp.pad(array, [(0, width - small)] + [(0, 0)] * (array.ndim - 1)),
            result,
        )

    return jax.lax.cond(live_count <= small, small_batch, lambda _: expand((), key, actions, states), None)


def _install(tree, frontier, depth, parent, action, new_index, live, step, state, max_depth):
    """Scatter one distinct edge per live lane; drop all padding writes out of bounds."""
    sentinel = tree.parents.shape[0]
    child_slot = jnp.where(live, new_index, sentinel)
    parent_slot = jnp.where(live, parent, sentinel)
    child_depth = depth[parent] + 1
    open_child = (step.terminal_outcome < 0) & (child_depth < max_depth)
    frontier = frontier.at[child_slot].set(jnp.where(open_child, jnp.sum(~step.invalid_actions, axis=1), 0), mode="drop")
    depth = depth.at[child_slot].set(child_depth, mode="drop")

    def write(table, value):
        return table.at[child_slot].set(value.astype(table.dtype), mode="drop")

    return tree.replace(
        parents=write(tree.parents, parent),
        children_index=tree.children_index.at[parent_slot, action].set(new_index, mode="drop"),
        node_to_play=write(tree.node_to_play, step.to_play),
        node_value_priors=write(tree.node_value_priors, step.value),
        node_value_alpha=write(tree.node_value_alpha, step.value),
        node_categorical_outcome=write(tree.node_categorical_outcome, step.terminal_outcome),
        edge_alpha=write(tree.edge_alpha, step.action_values),
        invalid_actions=write(tree.invalid_actions, step.invalid_actions),
        embeddings=jax.tree.map(write, tree.embeddings, state),
    ), frontier, depth


class _RepairRows(NamedTuple):
    edge_alpha: jax.Array
    edge_payload: jax.Array
    edge_outcome: jax.Array
    value: jax.Array
    outcome: jax.Array
    payload: jax.Array
    count: jax.Array
    frontier: jax.Array


def _repair_rows(tree, nodes, active, frontier, points, kernel, *, descendant_count=None, edge_visits=None,
                 compact=False):
    """Each writer owns a complete node. Children at greater depth are already final."""
    child = tree.children_index[nodes]
    visited = child >= 0
    safe = jnp.maximum(child, 0)
    player = tree.node_to_play[nodes, None]
    outcome = align_categorical_outcome(tree.node_categorical_outcome[safe], tree.node_to_play[safe], player, 2)
    outcome = jnp.where(visited, outcome, jnp.int8(-1))
    solved = outcome >= 0
    invalid = tree.invalid_actions[nodes]
    # Trees inherit the size of each child's subtree. In a DAG the child is
    # shared, so each incoming action supplies its own accepted traversal count.
    if edge_visits is None:
        evidence = jnp.where(visited, 1 + descendant_count[safe], 0)
    else:
        evidence = edge_visits[nodes]
    support = jnp.sum(evidence, axis=1, dtype=jnp.int32)
    edge_payload = jnp.where(solved, 1 + tree.node_payload[safe], evidence)

    aligned = align_outcome(tree.node_value_alpha[safe], tree.node_to_play[safe], player)
    edge_alpha = jnp.where((visited & ~solved)[..., None], aligned, tree.edge_alpha[nodes])
    effective = binned.categorical_edges(edge_alpha, outcome)
    if kernel == "cuda":
        from .native_binned import fused_backup
        value = fused_backup(effective, invalid, points, active)
    elif compact and effective.shape[-2:] == (82, 9) and jax.default_backend() == "gpu":
        from .single_tree_binned import backup
        value = backup(effective, invalid, points)
    else:
        def backup(edges, mask):
            return binned.weighted_sum(edges, binned.best_policy(edges, mask), points)

        value = backup(effective, invalid) if compact else only_repaired(backup, active, effective, invalid)

    win = (outcome == 1) & ~invalid
    has_win = jnp.any(win, axis=1)
    loss = jnp.any(~invalid, axis=1) & jnp.all(invalid | (outcome == 0), axis=1)
    node_outcome = jnp.where(has_win, 1, jnp.where(loss, 0, -1)).astype(jnp.int8)
    shortest = jnp.min(jnp.where(win, edge_payload, jnp.iinfo(jnp.int32).max), axis=1)
    longest = jnp.max(jnp.where(~invalid, edge_payload, 0), axis=1)
    payload = jnp.where(has_win, shortest, jnp.where(loss, longest, support))

    open_edges = jnp.where(visited, frontier[safe], 1)
    open_edges = jnp.where(invalid | solved, 0, open_edges)
    new_frontier = jnp.where(node_outcome < 0, jnp.sum(open_edges, axis=1), 0)
    return _RepairRows(edge_alpha, edge_payload, outcome, value, node_outcome, payload, support, new_frontier)


def _publish_rows(tree, nodes, active, counts, frontier, rows):
    slots = jnp.where(active, nodes, tree.parents.shape[0])

    def write(table, value):
        return table.at[slots].set(value.astype(table.dtype), mode="drop")

    if counts is not None:
        counts = write(counts, rows.count)
    return tree.replace(
        edge_alpha=write(tree.edge_alpha, rows.edge_alpha),
        edge_payload=write(tree.edge_payload, rows.edge_payload),
        edge_categorical_outcome=write(tree.edge_categorical_outcome, rows.edge_outcome),
        node_value_alpha=write(tree.node_value_alpha, rows.value),
        node_categorical_outcome=write(tree.node_categorical_outcome, rows.outcome),
        node_payload=write(tree.node_payload, rows.payload),
    ), counts, write(frontier, rows.frontier)


def _pack_dirty_nodes(nodes, here, sentinel):
    """Pack each dirty node once, before gathering any action or belief rows."""
    ordered = jnp.sort(jnp.where(here, nodes, sentinel))
    first = jnp.concatenate((jnp.array([True]), ordered[1:] != ordered[:-1]))
    keep = first & (ordered != sentinel)
    positions = jnp.cumsum(keep, dtype=jnp.int32)
    packed = jnp.zeros_like(nodes).at[jnp.where(keep, positions - 1, nodes.size)].set(ordered, mode="drop")
    return packed, positions[-1]


def _repair_packed(tree, nodes, here, counts, frontier, points, kernel):
    packed, count = _pack_dirty_nodes(nodes, here, tree.parents.shape[0])
    # Narrow levels gather only their compact prefix. Tile very broad levels
    # to bound the working set of the full binned backup.
    tile = min(nodes.size, 256)
    sizes = sorted({2, 8, 32, min(128, tile), tile})
    if nodes.size % tile:
        packed = jnp.pad(packed, (0, tile - nodes.size % tile))

    def one(i, state):
        tree, counts, frontier = state
        start = i * tile
        chunk = jax.lax.dynamic_slice_in_dim(packed, start, tile)
        active = jnp.arange(tile) < count - start

        def run(size):
            def compute(_):
                rows = _repair_rows(tree, chunk[:size], active[:size], frontier, points, kernel,
                                    descendant_count=counts, compact=True)
                if size == tile:
                    return rows
                return jax.tree.map(
                    lambda row: jnp.pad(row, [(0, tile - size)] + [(0, 0)] * (row.ndim - 1)), rows
                )
            return compute

        # Branch on compact results. Returning the entire updated tree from
        # each branch makes XLA copy full belief tables even for a root repair.
        index = jnp.sum(count - start > jnp.array(sizes[:-1]))
        updates = jax.lax.switch(index, tuple(map(run, sizes)), None)
        return _publish_rows(tree, chunk, active, counts, frontier, updates)

    initial = (tree, counts, frontier)
    if nodes.size <= tile:
        return one(0, initial)
    return jax.lax.fori_loop(0, (count + tile - 1) // tile, one, initial)


def _backward(tree, frontier, depth, descendant_count, parents, live, points, kernel):
    lanes = jnp.arange(parents.shape[0])
    # Keep shallow paths parked until the deeper ones have caught up. Grouping
    # merely by distance from each selected leaf would race on shared ancestors.
    deepest = jnp.max(jnp.where(live, depth[parents], 0))

    def layer(carry):
        level, nodes, tree, counts, frontier = carry
        here = live & (depth[nodes] == level)
        if nodes.size >= 64:
            tree, counts, frontier = _repair_packed(tree, nodes, here, counts, frontier, points, kernel)
        else:
            earlier = lanes[None, :] < lanes[:, None]
            duplicate = jnp.any((nodes[:, None] == nodes) & here[None, :] & earlier, axis=1)
            active = here & ~duplicate
            updates = _repair_rows(tree, nodes, active, frontier, points, kernel, descendant_count=counts)
            tree, counts, frontier = _publish_rows(tree, nodes, active, counts, frontier, updates)
        up = jnp.maximum(tree.parents[nodes], 0)
        return level - 1, jnp.where(here, up, nodes), tree, counts, frontier

    _, _, tree, counts, frontier = jax.lax.while_loop(
        lambda carry: carry[0] >= 0, layer, (deepest, parents, tree, descendant_count, frontier)
    )
    return tree, counts, frontier


def single_tree_search(env, evaluator, state, key, *, num_simulations, width, max_depth=None,
                       kernel="auto", prediction=None) -> Tree:
    """Search one board (batch dimension 1) using up to `width` new leaves per evaluation.

    The budget counts distinct fresh edges. Search stops early on a proof or exhaustion
    of the depth-limited frontier. Padding repeats a valid board only inside the
    evaluator's fixed-size batch. Evaluator outputs must be deterministic per board.
    Pass `prediction` to reuse an existing root evaluation.
    """
    if state.current_player.shape != (1,):
        raise ValueError("single_tree_search requires one board with leading batch dimension 1")
    if width < 1 or num_simulations < 0:
        raise ValueError("width must be positive and num_simulations nonnegative")
    if max_depth is not None and max_depth < 1 and num_simulations:
        raise ValueError("max_depth must be positive when requesting expansions")
    max_depth = num_simulations if max_depth is None else max_depth
    quota = min(width, max(num_simulations, 1))
    # XLA's CUDA command buffer can miscompile nested scalar gather/scatter
    # loops in one-lane search. Keep a masked scheduling lane on GPU; the
    # recurrent function below still receives exactly the requested batch.
    width = max(2, quota) if jax.default_backend() == "gpu" else quota

    if prediction is None:
        prediction = evaluator(state.observation)
    if prediction.alpha_v is None or prediction.alpha_q is None or prediction.support is None:
        raise ValueError("single_tree_search requires a binned value head, action head and support")
    if kernel not in ("auto", "cuda", "xla"):
        raise ValueError(f"unsupported single-tree backup kernel: {kernel}")
    if kernel == "auto":
        resolved = resolve_search_kernel(kernel, env, prediction.support.shape[-1])
        kernel = "cuda" if resolved == "fused" else resolved
    root_reward = state.rewards[jnp.arange(1), state.current_player]
    root = RootFnOutput(
        prior_logits=prediction.logits, value=prediction.alpha_v, action_values=prediction.alpha_q,
        embedding=state, terminal_outcome=jnp.where(
            state.terminated, terminal_outcome_from_reward(root_reward, 2), jnp.int8(-1)
        ), to_play=state.current_player,
    )
    batched = instantiate_tree_from_root(root, num_simulations, ~state.legal_action_mask)
    if not num_simulations:
        return batched
    tree = jax.tree.map(lambda x: x[0], batched)
    expand = make_dirichlet_expand_fn(env, evaluator, num_outcomes=2)
    depth = jnp.zeros(num_simulations + 1, dtype=jnp.int32)
    descendant_count = jnp.zeros_like(depth)
    frontier = jnp.zeros_like(depth).at[0].set(jnp.where(
        root.terminal_outcome[0] < 0, jnp.sum(state.legal_action_mask[0]), 0
    ))
    lanes = jnp.arange(width)

    def wave(carry):
        used, key, tree, frontier, depth, counts = carry
        key, select_key, expand_key, _ = jax.random.split(key, 4)
        live_count = jnp.minimum(jnp.minimum(quota, num_simulations - used), frontier[0])
        live = lanes < live_count
        parent, action = _select(tree, frontier, select_key, live_count, width, quota)
        # A padded PGX step must use a legal action even if its result is discarded.
        parent = jnp.where(live, parent, parent[0])
        action = jnp.where(live, action, action[0])
        parent_state = jax.tree.map(lambda table: table[parent[:quota]], tree.embeddings)
        step, child_state = _evaluate_frontier(
            expand, expand_key, action[:quota], parent_state, live_count, tree.num_actions
        )
        if width > quota:
            step, child_state = jax.tree.map(
                lambda row: jnp.broadcast_to(row, (width, *row.shape[1:])), (step, child_state)
            )
        tree, frontier, depth = _install(
            tree, frontier, depth, parent, action, used + 1 + lanes, live, step, child_state, max_depth
        )
        tree, counts, frontier = _backward(
            tree, frontier, depth, counts, parent, live, prediction.support, kernel
        )
        return used + live_count, key, tree, frontier, depth, counts

    _, _, tree, _, _, _ = jax.lax.while_loop(
        lambda carry: (carry[0] < num_simulations) & (carry[3][0] > 0),
        wave, (jnp.int32(0), key, tree, frontier, depth, descendant_count)
    )
    return jax.tree.map(lambda array: array[None], tree)
