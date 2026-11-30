"""Compare binned search with exhaustive minimax on sampled three-ply Hex3 positions."""
import argparse
from functools import cache
from itertools import combinations
from pathlib import Path
import random

from flax import nnx
import jax
import numpy as np

from omegaconf import OmegaConf
import orbax.checkpoint as ocp

from scacchi.network import build_model
from scacchi.envs import make_env
from scacchi.play_search import make_evaluator, make_search
from scacchi.types import (BinnedGraphSearchConfig, BinnedSingleTreeSearchConfig, BinnedThompsonSearchConfig, BinnedTreeSearchConfig,
                           RootPolicySupport, SearchConfig, SearchKind, load_config)

SIZE = 3
CELLS = tuple(range(9))
EMPTY = (0,) * 9


@cache
def connects(board, player):
    # Black connects top to bottom. White connects left to right.
    stack = list(CELLS[:SIZE] if player == 1 else CELLS[::SIZE])
    visited = set()
    while stack:
        i = stack.pop()
        if i in visited or board[i] != player:
            continue
        visited.add(i)
        x, y = divmod(i, SIZE)
        if (x if player == 1 else y) == SIZE - 1:
            return True
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < SIZE and 0 <= ny < SIZE:
                stack.append(SIZE * nx + ny)
    return False


def move(board, i, player):
    return board[:i] + (player,) + board[i + 1:]


@cache
def winning(board, player):
    if connects(board, -player):
        return False
    return any(not winning(move(board, i, player), -player)
               for i in CELLS if board[i] == 0)


def positions():
    mixed, lost = [], []
    for a, c in combinations(CELLS, 2):
        for b in CELLS:
            if b in (a, c):
                continue
            board = move(move(move(EMPTY, a, 1), b, -1), c, 1)
            good = {i for i, cell in enumerate(board)
                    if cell == 0 and not winning(move(board, i, -1), 1)}
            if not good:
                lost.append(((a, b, c), good))
            elif len(good) < 6:
                mixed.append(((a, b, c), good))
    rng = random.Random(7)
    return rng.sample(mixed, 24) + rng.sample(lost, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--kernel', choices=('xla', 'cuda'), default='xla')
    parser.add_argument('--simulations', type=int, default=16)
    parser.add_argument('--graph-search', action='store_true', help='check shared-node search against minimax')
    parser.add_argument('--widths', type=int, nargs='+', default=[0, 4, 8],
                        help='0 selects the tree search (width 1 with --graph-search); a width selects the single-tree search')
    args = parser.parse_args()
    if args.simulations < 0 or any(width < 0 for width in args.widths):
        parser.error("widths and simulations must be nonnegative")
    env = make_env('hex', SIZE)
    # Early binned checkpoints contain retired training loss settings. Only
    # the saved model and board configuration enter the inference calculation.
    options = ocp.CheckpointManagerOptions(read_only=True)
    with ocp.CheckpointManager(args.checkpoint.resolve(), options=options) as manager:
        step = manager.latest_step()
        meta = manager.restore(step, args=ocp.args.Composite(meta=ocp.args.JsonRestore()))["meta"]["config"]
        if meta["env"]["id"] != "hex" or meta["env"]["board_size"] != SIZE:
            raise ValueError("the minimax comparison requires a Hex3 checkpoint")
        config = load_config(OmegaConf.create({
            "env": meta["env"], "model": meta["model"],
            "selfplay": {"search": {"kind": "binned_thompson"}},
            "eval": {"player_search": {"kind": "binned_thompson"}},
        }))
        model = build_model(
            config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(0)
        )
        weights = manager.restore(step, args=ocp.args.Composite(model=ocp.args.StandardRestore(nnx.state(model))))
    nnx.update(model, weights["model"])
    init = env.init(jax.random.PRNGKey(0))

    @jax.jit
    def replay(actions):
        state, _ = jax.lax.scan(lambda st, a: (env.step(st, a), None), init, actions)
        return jax.tree.map(lambda x: x[None], state)

    cases = [(replay(np.array(moves, dtype=np.int32)), good) for moves, good in positions()]
    for width in args.widths:
        if args.graph_search:
            chosen = dict(kind="graph", graph=BinnedGraphSearchConfig(width=width or 1))
        elif width:
            chosen = dict(kind="single_tree", single_tree=BinnedSingleTreeSearchConfig(width=width, backup_kernel=args.kernel))
        else:
            chosen = dict(kind="tree", tree=BinnedTreeSearchConfig(backup_kernel=args.kernel))
        cfg = SearchConfig(
            kind=SearchKind.binned_thompson,
            binned_thompson=BinnedThompsonSearchConfig(
                num_simulations=args.simulations, root_policy_support=RootPolicySupport.search_evidence, **chosen,
            ),
        )

        @nnx.jit
        def run(model, state, key):
            result = make_search(env, make_evaluator(model), cfg)(state, key)
            return (result.metadata.search_action, result.metadata.v_target_outcome,
                    result.metadata.q_target_outcome)

        good_moves = proofs = edge_proofs = 0
        for i, (state, good) in enumerate(cases):
            action, root, edge = map(np.asarray, run(model, state, jax.random.PRNGKey(i)))
            good_moves += int(action[0]) in good
            if root[0] >= 0:
                assert bool(root[0]) == bool(good), (width, i, root, good)
                proofs += 1
            for a in np.nonzero(edge[0] >= 0)[0]:
                assert bool(edge[0, a]) == (a in good), (width, i, a, edge[0, a], good)
                edge_proofs += 1
        print(f'width={width} winning_action={good_moves}/24 certified_roots={proofs}/32 '
              f'certified_edges={edge_proofs}', flush=True)


if __name__ == '__main__':
    main()
