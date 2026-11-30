"""Thompson tree search on binned beliefs with the weighted-sum backup.

Reuses the Dirichlet tree for topology and exact proof propagation.
"""

import functools

import jax
import jax.numpy as jnp

from . import binned
from .dirichlet_mctx import RootFnOutput
from .dirichlet_mctx.action_selection import categorical_action, categorical_action_population, effective_action_alpha
from .dirichlet_mctx.native_targets import TARGET_BINNED
from .dirichlet_mctx.posterior_updates import _repair_inputs
from .dirichlet_mctx.search import search as tree_search
from .dirichlet_mctx.tree import PosteriorUpdate
from .dirichlet_q_search import make_dirichlet_expand_fn, terminal_outcome_from_reward


def action_selection(key, tree, node):
    invalid = tree.invalid_actions[node] | (tree.edge_categorical_outcome[node] >= 0)
    return binned.sample_action(key, effective_action_alpha(tree, node), invalid)


def only_repaired(compute, repaired, *operands):
    """``compute(*operands)`` on the lanes in ``repaired``; zeros elsewhere.

    A backward step visits one path node in every lane, but a lane whose path
    has already ended keeps its old value and its result would be discarded.
    The lanes that do need a repair are moved to the front and ``compute``
    runs on the smallest of a few fixed prefixes that holds them all. A lane's
    result does not depend on which prefix it was computed in.
    """
    lanes = repaired.shape[0]
    sizes = sorted({max(1, lanes >> halvings) for halvings in range(5)})
    order = jnp.argsort(~repaired, stable=True)
    count = jnp.sum(repaired)
    full = jax.eval_shape(compute, *operands)

    def on_prefix(size):
        def run(_):
            if size == lanes:
                return compute(*operands)
            rows = order[:size]
            return jnp.zeros(full.shape, full.dtype).at[rows].set(compute(*(operand[rows] for operand in operands)))

        return run

    branches = [lambda _: jnp.zeros(full.shape, full.dtype), *(on_prefix(size) for size in sizes)]
    # Branch 0 when no lane is repaired, otherwise the smallest prefix >= count.
    index = jnp.sum(count > jnp.asarray([0, *sizes[:-1]]))
    result = jax.lax.switch(index, branches, None)
    return jnp.where(repaired.reshape((lanes,) + (1,) * (result.ndim - 1)), result, 0)


def update_posterior(key, context, *, points, kernel: str = "xla"):
    """Node belief = law of ``sum_a pi(a) X_a`` over its current edge beliefs.

    ``pi`` is the probability that each move is best. There are no counts, no
    prior strength and no blend with the node's own value prediction.
    ``kernel="cuda"`` computes the same backup with ``scacchi.native_binned``.
    """
    del key
    prepared = _repair_inputs(context)
    edges = binned.categorical_edges(prepared.effective_alpha, context.node.edge_categorical_outcome)
    repaired = context.active & (prepared.n_down > 0)
    if kernel == "cuda":
        from .native_binned import fused_backup

        value = fused_backup(edges, context.node.invalid_actions, points, repaired)
    else:
        value = only_repaired(
            lambda edges, invalid: binned.weighted_sum(edges, binned.best_policy(edges, invalid), points),
            repaired, edges, context.node.invalid_actions,
        )
    value = jnp.where(repaired[..., None], value, context.node.value_alpha)
    return PosteriorUpdate(edge_alpha=prepared.edge_alpha, edge_payload=prepared.edge_payload, value_alpha=value)


def _kernels_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    from .native_binned._library import find_nvcc

    try:
        find_nvcc()
    except RuntimeError:
        return False
    return True


MAX_KERNEL_ACTIONS = 128
MAX_KERNEL_ATOMS = 129


def check_binned_search(env, config, *, stateful: bool = False) -> None:
    """Raise unless the search that ``config.kind`` names can run on this game and this machine.

    This is the one place that states what each search needs. Nothing falls back to another search:
    a need that is not met is an error that names it. ``stateful`` is true for self-play, which keeps
    a search's state from one move to the next; evaluation calls a search one position at a time.
    """
    from .types import BinnedSearchKind

    kind = BinnedSearchKind(config.kind)
    name = f"search.binned_thompson.kind={kind}"
    hex_env = getattr(env, "id", None) == "hex"
    backup_kernel = {BinnedSearchKind.tree: config.tree.backup_kernel, BinnedSearchKind.single_tree: config.single_tree.backup_kernel}.get(kind)
    needs_kernels = kind in {BinnedSearchKind.fused, BinnedSearchKind.fast} or backup_kernel == "cuda"

    if kind in {BinnedSearchKind.fused, BinnedSearchKind.fast} and not hex_env:
        raise ValueError(f"{name} supports Hex only")
    if needs_kernels and env.num_actions > MAX_KERNEL_ACTIONS:
        what = name if backup_kernel is None else f"{name} with backup_kernel=cuda"
        raise ValueError(f"{what} needs at most {MAX_KERNEL_ACTIONS} moves; this game has {env.num_actions}")
    if kind == BinnedSearchKind.tree and config.tree.env_kernel == "cuda":
        from .native_binned import go_rules

        if not go_rules.supports(env):
            raise ValueError("search.binned_thompson.tree.env_kernel=cuda needs pgx Go on a board of at most 9x9")
        needs_kernels = True
    if kind == BinnedSearchKind.fast and not stateful:
        if config.fast.subtree_reuse:
            raise ValueError(
                "search.binned_thompson.fast.subtree_reuse=true needs self-play: a search called one position "
                "at a time keeps no tree between moves. Set it to false for evaluation"
            )
        if config.fast.playout_cap_prob < 1.0:
            raise ValueError("search.binned_thompson.fast.playout_cap_prob < 1 is a self-play option; set it to 1.0 for evaluation")
    if needs_kernels and not _kernels_available():
        raise ValueError(f"{name} needs a CUDA GPU and nvcc to build its kernels")


def _require_kernel_atoms(config, atoms: int) -> None:
    if not 2 <= atoms <= MAX_KERNEL_ATOMS:
        raise ValueError(f"search.binned_thompson.kind={config.kind} with a CUDA backup needs 2 to {MAX_KERNEL_ATOMS} atoms; got {atoms}")


def _targets_from_tree(tree, legal, tie_key, config, q_supervision_config):
    from .play_search import _normalize_policy_on_support, _root_policy_support, targets_from_summary

    summary = tree.summary()
    support = _root_policy_support(legal, summary.visit_counts > 0, summary.q_categorical_outcome, config.root_policy_support)
    probs = binned.categorical_edges(summary.alpha, summary.q_categorical_outcome)
    policy = binned.best_policy(probs, ~support)
    solved_policy = categorical_action_population(
        summary.v_categorical_outcome, summary.q_categorical_outcome,
        summary.q_categorical_distance, ~support, num_outcomes=2,
    )
    solved = summary.v_categorical_outcome >= 0
    policy = jnp.where(solved[:, None], solved_policy, policy)
    policy = _normalize_policy_on_support(policy, support, temperature=config.policy_target_temperature)
    solved_action = categorical_action(
        tie_key, summary.v_categorical_outcome, summary.q_categorical_outcome,
        summary.q_categorical_distance, ~support, num_outcomes=2,
    )
    action = jnp.where(solved, solved_action, jnp.argmax(policy, axis=-1)).astype(jnp.int32)
    return targets_from_summary(summary, policy, action, legal, q_supervision_config, unresolved_kind=TARGET_BINNED)


def make_binned_search(env, evaluator, config, q_supervision_config):
    """The search ``config.kind`` names, called one batch of positions at a time."""
    from .play_search import targets_from_summary
    from .types import BinnedSearchKind, RootPolicySupport

    check_binned_search(env, config)
    kind = BinnedSearchKind(config.kind)

    if kind == BinnedSearchKind.graph:
        from .binned_graph import graph_search

        def search_graph(state, key):
            search_key, tie_key = jax.random.split(key)
            graph = graph_search(
                env, evaluator, state, search_key,
                num_simulations=config.num_simulations,
                width=config.graph.width,
                merge_transpositions=config.graph.merge_transpositions,
                max_depth=config.max_depth,
            )
            return _targets_from_tree(graph, state.legal_action_mask, tie_key, config, q_supervision_config)

        return search_graph

    if kind == BinnedSearchKind.single_tree:
        from .single_tree_search import single_tree_search

        def search_single_tree(state, key):
            search_key, tie_key = jax.random.split(key)
            tree = single_tree_search(
                env, evaluator, state, search_key,
                num_simulations=config.num_simulations,
                width=config.single_tree.width,
                max_depth=config.max_depth,
                kernel=config.single_tree.backup_kernel,
            )
            return _targets_from_tree(tree, state.legal_action_mask, tie_key, config, q_supervision_config)

        return search_single_tree

    if kind == BinnedSearchKind.fast:
        from .native_binned.inkling import PackedInkling
        from .native_binned.kata_tf import PackedKataTf, PackedKataTfSm120, SM120_MODES
        from .native_binned.network import empty_position_cache
        from .native_binned.search import fused_fast_search

        kernel = getattr(evaluator, "kernel", None)
        packed = getattr(evaluator, "packed", None)
        packed_network = packed is not None and hasattr(evaluator, "support") and (
            kernel == "int8"
            or (isinstance(packed, (PackedInkling, PackedKataTf, PackedKataTfSm120)) and (kernel == "cuda" or kernel in SM120_MODES))
        )
        if not packed_network:
            raise ValueError(
                "search.binned_thompson.kind=fast needs a packed native network: network_kernel=int8 for AZBinnedNet, "
                "int8 or cuda for AZInklingBinnedNet, int8 or an SM120 mode for the flat AZKataTransformerBinnedNet"
            )

        def search_fast(state, key):
            support_pts = evaluator.support
            atoms = int(support_pts.shape[-1])
            cache = empty_position_cache(env.num_actions, atoms, enabled=config.fast.position_cache)
            summary, policy, action, _, _ = fused_fast_search(
                evaluator.packed,
                state,
                key,
                points=support_pts,
                num_simulations=config.num_simulations,
                max_depth=config.max_depth,
                tree_carry=None,
                cache=cache,
                subtree_reuse=False,
                use_cache=config.fast.position_cache,
                early_stop_prob=config.fast.early_stop_prob,
                early_stop_evpi=config.fast.early_stop_evpi,
                min_stop_nodes=config.fast.min_stop_nodes,
                support_search_evidence=(config.root_policy_support == RootPolicySupport.search_evidence),
                policy_target_temperature=config.policy_target_temperature,
                layers_per_block=int(getattr(evaluator, "layers_per_block", 2)),
            )
            return targets_from_summary(
                summary, policy, action, state.legal_action_mask, q_supervision_config, unresolved_kind=TARGET_BINNED
            )

        return search_fast

    fused = kind == BinnedSearchKind.fused
    backup_kernel = "cuda" if fused else config.tree.backup_kernel
    env_step = None
    if not fused and config.tree.env_kernel == "cuda":
        from .native_binned import go_rules

        env_step = go_rules.make_native_step(env)
    expand = make_dirichlet_expand_fn(env, evaluator, num_outcomes=2, env_step=env_step)

    def search(state, key):
        prediction = evaluator(state.observation)
        if backup_kernel == "cuda":
            _require_kernel_atoms(config, int(prediction.support.shape[-1]))
        repair = functools.partial(update_posterior, points=prediction.support, kernel=backup_kernel)
        reward = state.rewards[jnp.arange(state.rewards.shape[0]), state.current_player]
        root = RootFnOutput(
            prior_logits=prediction.logits,
            value=prediction.alpha_v,
            action_values=prediction.alpha_q,
            embedding=state,
            terminal_outcome=jnp.where(state.terminated, terminal_outcome_from_reward(reward, 2), jnp.int8(-1)),
            to_play=state.current_player,
        )
        search_key, tie_key = jax.random.split(key)
        if fused:
            from .native_binned.search import fused_search

            tree = fused_search(
                evaluator, state, root, search_key, points=prediction.support,
                num_simulations=config.num_simulations, max_depth=config.max_depth,
                cohorts=config.fused.cohorts,
            )
        else:
            tree = tree_search(
                params=(), rng_key=search_key, root=root, recurrent_fn=expand,
                action_selection_fn=action_selection, posterior_update=repair,
                num_simulations=config.num_simulations, max_depth=config.max_depth,
                invalid_actions=~state.legal_action_mask, num_outcomes=2,
            )
        return _targets_from_tree(tree, state.legal_action_mask, tie_key, config, q_supervision_config)

    return search
