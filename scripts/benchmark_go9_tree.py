"""Compare fresh Go9 tree expansions to the same BF16 Flax network in isolation.

Pass the checkpoint step directory and optionally SCACCHI_BENCH_SOURCE pointing
at a historical checkout. Only pure JAX/Flax and the full XLA binned backup run.
"""
import argparse
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(os.environ.get('SCACCHI_BENCH_SOURCE', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import orbax.checkpoint as ocp

from scacchi.binned_search import _targets_from_tree
from scacchi.envs import make_env
from scacchi.network import build_model
from scacchi.play_search import make_evaluator
from scacchi import single_tree_search as implementation
from scacchi.single_tree_search import single_tree_search
from scacchi.types import BinnedThompsonSearchConfig, QSupervisionConfig, load_config


def wave_sizes(parents, invalid, players, terminal, rewards, width, depth_limit):
    """Replay topology by wave on the host. Rebuild reachable open edges at each barrier."""
    parents = parents[0]
    n = int((parents[1:] >= 0).sum())
    invalid, players, terminal, rewards = invalid[0, :n + 1], players[0], terminal[0], rewards[0]
    depth = np.zeros(n + 1, int)
    children = [[] for _ in range(n + 1)]
    legal = (~invalid).sum(axis=1)
    front = np.zeros(n + 1, int)
    outcome = np.full(n + 1, -1)
    front[0] = 0 if terminal[0] else legal[0]
    used, counts = 0, []
    while used < n:
        count = min(width, front[0], n - used)
        if count < 1:
            raise AssertionError('tree contains expansions beyond an exhausted frontier')
        dirty = set()
        for node in range(used + 1, used + count + 1):
            parent = parents[node]
            assert 0 <= parent <= used
            children[parent].append(node)
            depth[node] = depth[parent] + 1
            if terminal[node]:
                outcome[node] = int(rewards[node, players[node]] > 0)
            elif depth[node] < depth_limit:
                front[node] = legal[node]
            while parent >= 0 and parent not in dirty:
                dirty.add(parent)
                parent = parents[parent]
        for node in sorted(dirty, reverse=True):
            kids = children[node]
            unexplored = legal[node] - len(kids)
            assert unexplored >= 0
            known = [int(outcome[c] if players[c] == players[node] else 1 - outcome[c])
                     for c in kids if outcome[c] >= 0]
            if 1 in known:
                outcome[node] = 1
            elif len(known) == legal[node] and legal[node] > 0:
                outcome[node] = 0
            front[node] = 0 if outcome[node] >= 0 else unexplored + sum(front[c] for c in kids)
        counts.append(int(count))
        used += count
    return n, counts, int(depth.max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='numbered checkpoint step')
    p.add_argument('--widths', type=int, nargs='+', default=[16, 64, 128, 256, 512, 1024, 2048])
    p.add_argument('--budget', type=int, default=8192)
    p.add_argument('--depth', type=int, default=32)
    p.add_argument('--plies', type=int, default=8)
    p.add_argument('--leaf-tile-size', type=int, help='physical evaluator tile size for a tiled search implementation (accounting only)')
    p.add_argument('--infer-chunk-size', type=int, help='override transformer inference chunk size; 0 disables chunking')
    p.add_argument('--state-seed', type=int, default=7)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--mode', choices=['both', 'network', 'search', 'step', 'phases'], default='both')
    p.add_argument('--hlo-directory', type=Path, help='optional destination for compiled search HLO')
    p.add_argument('--output', type=Path, help='append JSONL results as each width completes')
    p.add_argument('--label', default='candidate')
    args = p.parse_args()
    if min(args.widths + [args.budget, args.repeats, args.depth]) <= 0 or args.plies < 0:
        p.error('widths, budget, repeats and depth must be positive; plies must be nonnegative')
    device = jax.devices()[0]
    step = args.checkpoint.resolve()
    config = json.loads((step / 'meta' / 'metadata').read_text())['config']
    if config['model']['compute_dtype'] != 'bfloat16' or config['model'].get('fp8_training'):
        p.error('a BF16 checkpoint is required')
    env = make_env('go_9x9')
    model_cfg = load_config(OmegaConf.create({'model': config['model'], 'env': config['env'],
                                            'selfplay': {'search': {'kind': 'policy'}},
                                            'eval': {'player_search': {'kind': 'policy'}}}))
    model = build_model(model_cfg, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(0))
    with ocp.StandardCheckpointer() as manager:
        nnx.update(model, manager.restore(step / 'model', target=nnx.state(model)))
    if args.infer_chunk_size is not None:
        if args.infer_chunk_size < 0 or not hasattr(model, 'infer_chunk_size'):
            p.error('chunk size override requires a transformer and a nonnegative size')
        model.infer_chunk_size = args.infer_chunk_size
    assert model.dtype == jnp.bfloat16
    graph, weights = nnx.split(model)

    @jax.jit
    def make_board(key):
        root = env.init(key)
        def move(state, k):
            action = jax.random.categorical(k, jnp.where(state.legal_action_mask, 0., -jnp.inf))
            return env.step(state, action), None
        return jax.lax.scan(move, root, jax.random.split(key, args.plies))[0]

    state = jax.tree.map(lambda x: x[None], make_board(jax.random.PRNGKey(args.state_seed)))
    assert not state.terminated[0]
    pred = jax.eval_shape(make_evaluator(model), state.observation)
    assert pred.alpha_v.shape == (1, 9) and pred.alpha_q.shape == (1, 82, 9)
    assert pred.alpha_v.dtype == jnp.float32 and pred.alpha_q.dtype == jnp.float32
    sconfig = BinnedThompsonSearchConfig(num_simulations=args.budget, max_depth=args.depth, search_kernel='xla')
    source_sha = hashlib.sha256((ROOT / 'scacchi/single_tree_search.py').read_bytes()).hexdigest()[:16]
    sources = [ROOT / 'scacchi' / name for name in (
        'single_tree_search.py', 'dirichlet_q_search.py', 'binned.py', 'binned_search.py', 'network.py', 'envs.py')]
    sources += list((ROOT / 'scacchi').glob('single_tree_*.py'))
    digests = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()[:16] for file in sorted(set(sources))}
    flags = os.environ.get('XLA_FLAGS', '')
    metadata = dict(label=args.label, source_sha=source_sha, source_digests=digests, device=device.device_kind, jax=jax.__version__,
                    model=type(model).__name__, trunk_dtype=jnp.dtype(model.dtype).name,
                    q_shape=list(pred.alpha_q.shape[1:]), q_dtype=str(pred.alpha_q.dtype),
                    v_shape=list(pred.alpha_v.shape[1:]), v_dtype=str(pred.alpha_v.dtype),
                    infer_chunk_size=getattr(model, 'infer_chunk_size', None), leaf_tile_size=args.leaf_tile_size, checkpoint=step.parent.name + '/' + step.name,
                    state_seed=args.state_seed, plies=args.plies, depth_limit=args.depth, budget=args.budget, flags=flags)

    def emit(**row):
        record = json.dumps(dict(**metadata, **row))
        print(record, flush=True)
        if args.output:
            with args.output.open('a') as dest:
                print(record, file=dest)

    def device_snapshot():
        if device.platform != 'gpu':
            return None
        def query(fields):
            result = subprocess.run(['nvidia-smi', fields, '--format=csv,noheader,nounits'],
                                    text=True, capture_output=True, check=True)
            return result.stdout.strip().splitlines()
        return {'utc': datetime.now(timezone.utc).isoformat(), 'benchmark_pid': os.getpid(),
                'gpu_util_and_used_mib': query('--query-gpu=utilization.gpu,memory.used'),
                'compute_pid_and_used_mib': query('--query-compute-apps=pid,used_gpu_memory')}

    def measure(fun, inputs, seeds, decode, width, mode):
        start = time.perf_counter()
        compiled = jax.jit(fun).lower(*inputs, seeds[0]).compile()
        compile_s = time.perf_counter() - start
        memory = compiled.memory_analysis()
        if args.hlo_directory and mode == 'search':
            args.hlo_directory.mkdir(parents=True, exist_ok=True)
            path = args.hlo_directory / f'{args.label}-w{width}-n{args.budget}.hlo'
            path.write_text(compiled.as_text())
        ms, stats = [], []
        before = device_snapshot()
        for i, seed in enumerate(seeds):
            t = time.perf_counter()
            result = jax.block_until_ready(compiled(*inputs, seed))
            sec = time.perf_counter() - t
            if i >= 2:
                ms.append(sec * 1000)
                stats.append(decode(result))
        rates = [1000 * row['fresh'] / t for row, t in zip(stats, ms)]
        emit(mode=mode, width=width, gpu_before=before, gpu_after=device_snapshot(), compile_s=compile_s, warmups=2, warm_ms=ms,
             rows_per_second=statistics.median(rates), rows_per_second_samples=rates, stats=stats,
             executable_temp_bytes=memory.temp_size_in_bytes, executable_output_bytes=memory.output_size_in_bytes,
             allocator_peak_bytes=(device.memory_stats() or {}).get('peak_bytes_in_use'))

    keys = jax.random.split(jax.random.PRNGKey(171), args.repeats + 2)
    jax.block_until_ready((keys, state, weights))
    for width in args.widths:
        if args.mode in ('step', 'phases', 'network', 'both'):
            # Materialized positions as dynamic input, including every network head.
            states = jax.block_until_ready(jax.vmap(make_board)(jax.random.split(jax.random.PRNGKey(33), width)))
        if args.mode in ('step', 'phases'):
            actions = jax.random.categorical(jax.random.PRNGKey(59), jnp.where(states.legal_action_mask, 0., -jnp.inf))
            def step_batch(states, actions, key):
                return jax.vmap(env.step)(states, actions)
            measure(step_batch, (states, actions), keys, lambda _: {'fresh': width}, width, 'step')
        if args.mode in ('network', 'phases', 'both'):
            def forward(weights, boards, key):
                return make_evaluator(nnx.merge(graph, weights))(boards)
            measure(forward, (weights, states.observation), keys, lambda _: {'fresh': width}, width, 'network')
        if args.mode in ('search', 'both'):
            def search(weights, st, key):
                search_key, tie_key = jax.random.split(key)
                tree = single_tree_search(env, make_evaluator(nnx.merge(graph, weights)), st, search_key,
                                          num_simulations=args.budget, max_depth=args.depth, width=width, kernel='xla')
                target = _targets_from_tree(tree, st.legal_action_mask, tie_key, sconfig, QSupervisionConfig())
                return (tree.parents, tree.invalid_actions, tree.node_to_play, tree.embeddings.terminated,
                        tree.embeddings.rewards, target)
            def decode(result):
                n, waves, max_depth = wave_sizes(*jax.device_get(result[:5]), min(width, args.budget), args.depth)
                logical_width = min(width, args.budget)
                prefix = 1 << (env.num_actions - 1).bit_length()
                # Mirror the static prefix table of the traced search version.
                # a8fde2c evaluates a complete batch even when fewer edges fit.
                has_prefix = hasattr(implementation, '_evaluate_frontier')
                def evaluated_rows(count):
                    if has_prefix and count <= prefix:
                        return min(logical_width, prefix)
                    if args.leaf_tile_size and logical_width > args.leaf_tile_size:
                        tile = args.leaf_tile_size
                        return ((count + tile - 1) // tile) * tile
                    return logical_width
                physical = [evaluated_rows(count) for count in waves]
                physical_rows = sum(physical)
                targets = jax.device_get(result[-1])
                belief = targets.prediction.alpha_v[0]
                assert np.isfinite(belief).all() and np.isclose(belief.sum(), 1., atol=3e-5)
                return dict(fresh=n, waves=len(waves), fill=n / physical_rows if physical_rows else 0.,
                            root_action=int(targets.metadata.search_action[0]), root_belief=belief.tolist(),
                            physical_leaf_evals=physical_rows, root_evals=1,
                            batch_histogram=dict(Counter(waves)), physical_batch_histogram=dict(Counter(physical)),
                            max_depth=max_depth)
            measure(search, (weights, state), keys, decode, width, 'search')
        jax.clear_caches()


if __name__ == '__main__':
    main()
