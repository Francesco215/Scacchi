"""Time a single-board search with one trained or randomly initialized model.

Example from the repo root (with its dependencies installed):

    python scripts/benchmark_single_tree.py --checkpoint checkpoints/fast_hex8_binned_seed0

Each measurement covers root inference, tree search, and a device synchronization.
Report committed new edges to distinguish reduced work or early proofs from speedup.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

# These benchmark helpers also set the repo's usual GPU command-buffer flags.
from check_fused_search import build, make_trees
from profile_search import random_positions

from flax import nnx
import jax
import numpy as np

from scacchi.play_search import make_evaluator
from scacchi.single_tree_search import single_tree_search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-name', default='hex8')
    parser.add_argument('--checkpoint', help='directory containing numbered checkpoint steps')
    parser.add_argument('--simulations', type=int, default=32)
    parser.add_argument('--widths', type=int, nargs='+', default=[1, 4, 8, 16])
    parser.add_argument('--plies', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--kernel', choices=['cuda', 'xla'], default='cuda')
    parser.add_argument('--network', choices=['flax', 'int8'], default='int8',
                        help='int8 compares the native fast search and waves with the same packed AZBinnedNet')
    args = parser.parse_args()
    if args.repeats < 1 or args.simulations < 1 or args.plies < 0:
        parser.error('need positive simulations and repeats and nonnegative plies')
    config, env, model = build(args.config_name, 1, args.checkpoint, args.simulations)
    state = jax.jit(random_positions, static_argnums=(0, 1, 2))(env, 1, args.plies, jax.random.PRNGKey(7))
    if bool(state.terminated[0]):
        parser.error('the sampled board is terminal; reduce --plies')
    keys = [jax.random.PRNGKey(i) for i in range(args.repeats + 2)]
    jax.block_until_ready((state, keys))

    def measure(name, run, parents_of=lambda result: result.parents):
        for key in keys[:2]:
            jax.block_until_ready(run(model, state, key))
        latencies, edges, max_depths, root_children = [], [], [], []
        for key in keys[2:]:
            started = time.perf_counter()
            tree = jax.block_until_ready(run(model, state, key))
            latencies.append(1000 * (time.perf_counter() - started))
            parents = np.asarray(parents_of(tree))[0]
            edges.append(int(np.count_nonzero(parents[1:] >= 0)))
            depth = np.zeros(parents.shape, dtype=int)
            for node, parent in enumerate(parents[1:], start=1):
                if parent >= 0:
                    depth[node] = depth[parent] + 1
            max_depths.append(int(depth.max()))
            root_children.append(int(np.count_nonzero(parents[1:] == 0)))
        print(json.dumps(dict(method=name, median_ms=statistics.median(latencies),
                              latencies_ms=latencies, expanded_edges=edges, max_depths=max_depths,
                              root_children=root_children)), flush=True)

    print(json.dumps(dict(device=jax.devices()[0].device_kind, model=type(model).__name__,
                          checkpoint=args.checkpoint, seed=7, **{key: getattr(args, key) for key in
                          ('config_name', 'plies', 'simulations', 'widths', 'repeats', 'kernel', 'network')})), flush=True)
    if args.network == 'int8':
        benchmark_native(config, env, model, args, measure)
        return

    if args.kernel == 'cuda':
        _, fused = make_trees(env, model, config.selfplay.search.binned_thompson)
        measure('serial-fused', fused)

    def make_wave(width):
        @nnx.jit
        def run(model, state, key):
            return single_tree_search(env, make_evaluator(model), state, key,
                                      num_simulations=args.simulations, width=width, kernel=args.kernel)
        return run

    for width in args.widths:
        measure(f'wave-{width}', make_wave(width))


def benchmark_native(config, env, model, args, measure):
    from scacchi.binned_search import _targets_from_tree
    from scacchi.dirichlet_mctx.native_targets import TARGET_BINNED
    from scacchi.native_binned.network import empty_position_cache, make_native_evaluator
    from scacchi.native_binned.search import fused_fast_search
    from scacchi.play_search import targets_from_summary
    from scacchi.types import RootPolicySupport

    # Pack once, as for a fixed checkpoint in one-board play. Both paths produce
    # the normal public root targets, plus parents for the post-timing work check.
    evaluator = make_native_evaluator(model, 'int8')
    search_cfg = config.selfplay.search.binned_thompson
    supervision = config.training.losses.q_supervision

    @jax.jit
    def fast(state, key):
        cache = empty_position_cache(env.num_actions, int(evaluator.support.size), enabled=False)
        summary, policy, action, carry, _ = fused_fast_search(
            evaluator.packed, state, key, points=evaluator.support, cache=cache,
            num_simulations=args.simulations, max_depth=args.simulations, subtree_reuse=False,
            use_cache=False, min_stop_nodes=args.simulations + 1, early_stop_evpi=0.,
            support_search_evidence=(search_cfg.root_policy_support == RootPolicySupport.search_evidence),
            policy_target_temperature=search_cfg.policy_target_temperature,
        )
        targets = targets_from_summary(summary, policy, action, state.legal_action_mask,
                                       supervision, unresolved_kind=TARGET_BINNED)
        return carry.parents, targets

    def make_wave(width):
        @jax.jit
        def wave(state, key):
            search_key, tie_key = jax.random.split(key)
            tree = single_tree_search(env, evaluator, state, search_key, num_simulations=args.simulations,
                                      width=width, kernel=args.kernel)
            targets = _targets_from_tree(tree, state.legal_action_mask, tie_key, search_cfg, supervision)
            return tree.parents, targets
        return wave

    measure('int8-serial-fast', lambda _, state, key: fast(state, key), lambda output: output[0])
    for width in args.widths:
        wave = make_wave(width)
        measure(f'int8-wave-{width}', lambda _, state, key: wave(state, key), lambda output: output[0])


if __name__ == '__main__':
    main()
