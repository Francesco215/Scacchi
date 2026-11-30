"""Compare Go 9x9 checkpoint inference modes against the local PGX Gumbel-32 baseline.

python -m scripts.eval_go9_inference CHECKPOINT --baseline-dir BASELINES
"""

import argparse
import json
from pathlib import Path

from scacchi import train as _training_entry  # Use the training loop's XLA settings.
import jax
import numpy as np
import pgx

from scacchi.checkpoint import config_from_checkpoint, from_pretrained
from scacchi.envs import make_env
from scacchi.evaluations import make_mcts_evaluate
from scacchi.native_binned.kata_tf import SM120_MODES
from scacchi.types import SearchKind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=13579)
    parser.add_argument("--modes", nargs="+", choices=("xla", "int8", *SM120_MODES),
                        default=("int8", "nvfp4_rtn", "nvfp4_ffn_l3"))
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("--games must be positive and even for color-balanced starts")

    config = config_from_checkpoint(args.checkpoint)
    if config.env.id != "go_9x9" or config.eval.player_search.kind != SearchKind.binned_thompson:
        parser.error("expected a Go 9x9 checkpoint with binned Thompson player search")
    baseline = "go_9x9_v0"
    if not (args.baseline_dir / f"{baseline}.ckpt").is_file():
        parser.error(f"{args.baseline_dir} must contain {baseline}.ckpt")
    config.eval.batch_size = args.games
    config.eval.stratified_eval = True
    config.eval.baseline_id = baseline
    config.eval.player_search.binned_thompson.num_simulations = 32
    config.eval.baseline_search.kind = SearchKind.gumbel
    config.eval.baseline_search.gumbel.num_simulations = 32
    env = make_env(config.env.id, config.env.board_size)
    model = from_pretrained(str(args.checkpoint), env)
    opponent = pgx.make_baseline_model(baseline, download_dir=str(args.baseline_dir.resolve()))
    modes = list(dict.fromkeys(args.modes))
    if "int8" in modes:
        modes.remove("int8")
        modes.insert(0, "int8")

    reference = None
    for mode in modes:
        config.eval.player_search.binned_thompson.network_kernel = mode
        evaluate = make_mcts_evaluate(env, config, opponent)
        returns = np.asarray(evaluate(jax.random.PRNGKey(args.seed), model))
        wins = returns > 0
        result = dict(mode=mode, seed=args.seed, games=args.games, simulations=32,
                      wins=int(wins.sum()), win_rate=float(wins.mean()),
                      draws=int(np.count_nonzero(returns == 0)),
                      black_wins=int(wins[:args.games // 2].sum()),
                      white_wins=int(wins[args.games // 2:].sum()))
        if mode == "int8":
            reference = wins
        elif reference is not None:
            result.update(wins_gained_vs_int8=int(np.count_nonzero(wins & ~reference)),
                          wins_lost_vs_int8=int(np.count_nonzero(~wins & reference)))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
