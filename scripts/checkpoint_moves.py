"""Print one Hex self-play move list from the latest saved checkpoint.

Example:
    uv run python scripts/checkpoint_moves.py checkpoints/hex5_chat_demo
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from flax import nnx
import jax
import numpy as np

from scacchi.checkpoint import config_from_checkpoint, from_pretrained
from scacchi.envs import make_env
from scacchi.play import play_training
from scacchi.play_search import make_search_player
from scacchi.types import BinnedSearchKind, SearchKind


def _column_name(index: int) -> str:
    if index < 0:
        raise ValueError(f"column index must be nonnegative; got {index}")
    name = ""
    while True:
        index, remainder = divmod(index, 26)
        name = chr(ord("A") + remainder) + name
        if index == 0:
            return name
        index -= 1


def hex_action_to_coordinate(action: int, board_size: int) -> str:
    if not 0 <= action < board_size * board_size:
        raise ValueError(
            f"Hex action {action} is outside a {board_size}x{board_size} board"
        )
    row, column = divmod(action, board_size)
    return f"{_column_name(column)}{row + 1}"


def _first_game_actions(
    actions: Any,
    terminated: Any,
) -> tuple[int, ...]:
    actions = np.asarray(jax.device_get(actions))
    terminated = np.asarray(jax.device_get(terminated), dtype=np.bool_)
    terminal_steps = np.flatnonzero(terminated)
    if terminal_steps.size == 0:
        raise RuntimeError(
            "self-play did not terminate within the game move limit"
        )
    end = int(terminal_steps[0]) + 1
    return tuple(int(action) for action in actions[:end])


def moves_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    seed: int = 0,
    single_tree_width: int | None = None,
    graph_search: bool = False,
) -> tuple[str, ...]:
    config = config_from_checkpoint(checkpoint_path)
    if config.env.id != "hex" or config.env.board_size is None:
        raise ValueError(
            "checkpoint_moves.py currently supports Hex checkpoints only; "
            f"got env.id={config.env.id!r}"
        )

    search = config.selfplay.search
    if graph_search or single_tree_width is not None:
        if search.kind != SearchKind.binned_thompson:
            raise ValueError("graph search and single-tree width require a binned Thompson checkpoint")
        binned_config = search.binned_thompson
        # --graph-search selects the graph search, and a width is then its wave width. A width alone
        # widens the graph search if the checkpoint's run used it, and selects the single-tree search otherwise.
        if graph_search or binned_config.kind == BinnedSearchKind.graph:
            graph = binned_config.graph if single_tree_width is None else replace(binned_config.graph, width=single_tree_width)
            binned_config = replace(binned_config, kind=BinnedSearchKind.graph, graph=graph)
        else:
            binned_config = replace(
                binned_config, kind=BinnedSearchKind.single_tree,
                single_tree=replace(binned_config.single_tree, width=single_tree_width),
            )
        search = replace(search, binned_thompson=binned_config)
    env = make_env(config.env.id, config.env.board_size)
    model = from_pretrained(str(checkpoint_path), env, rngs=nnx.Rngs(seed))

    @nnx.jit
    def play_one_game(model: nnx.Module, rng_key: jax.Array):
        player = make_search_player(
            env,
            model,
            search,
            config.selfplay.action_commitment,
            q_supervision_config=config.training.losses.q_supervision,
        )
        data = play_training(
            env,
            player,
            rng_key,
            batch_size=1,
            # Persistent training checkpoints can store a short rollout segment.
            # With the swap rule disabled a Hex game lasts at most size² moves.
            max_num_steps=max(int(config.selfplay.max_num_steps), config.env.board_size**2),
        )
        return data.played_action[0], data.terminated[0]

    actions, terminated = play_one_game(model, jax.random.PRNGKey(seed))
    game_actions = _first_game_actions(actions, terminated)
    return tuple(
        hex_action_to_coordinate(action, config.env.board_size)
        for action in game_actions
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load the latest model in a Hex checkpoint directory, play one "
            "self-play game with its stored settings, and print JSON moves."
        )
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Orbax checkpoint directory containing numbered step folders",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="self-play RNG seed (default: 0)",
    )
    parser.add_argument(
        "--single-tree-width", type=int,
        help="search one binned tree with up to this many fresh leaves per network call",
    )
    parser.add_argument("--graph-search", action="store_true", help="share transposed positions in the JAX search")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    moves = moves_from_checkpoint(args.checkpoint, seed=args.seed, single_tree_width=args.single_tree_width,
                                  graph_search=args.graph_search)
    print(json.dumps(moves))


if __name__ == "__main__":
    main()
