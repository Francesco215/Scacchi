"""The native Go step against pgx, with what each comparison covered, and its speed.

Uses the machinery of tests/test_go_rules.py and prints, for each configuration, the number of lanes whose
leaves differed (it must be none) and how often each rule came up.

    PYTHONPATH=. python scripts/check_go_rules.py                    # small boards, a slice of 4x4, random games
    PYTHONPATH=. python scripts/check_go_rules.py --all-4x4          # every one of the 43 million 4x4 colourings
    PYTHONPATH=. python scripts/check_go_rules.py --roots roots.npz  # also real positions (see --help)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from scacchi.train import jax  # noqa: E402  (sets the XLA flags before JAX starts)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import test_go_rules as t  # noqa: E402


def report(title, tally, started):
    bad = tally.mismatches()
    print(f"{title}: {tally.count('steps'):,} steps in {time.perf_counter() - started:.0f} s; differing leaves: {bad or 'none'}")
    print("   " + ", ".join(f"{name} {value:,}" for name, value in tally.summary().items() if name != "steps"), flush=True)
    return not bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-4x4", action="store_true", help="every 4x4 colouring instead of a slice (minutes of GPU)")
    parser.add_argument("--roots", type=Path, help="npz of real root inputs of a 9x9 Go search: arrays leaf0, leaf1, ... holding "
                                                   "jax.tree.leaves((RootFnOutput, invalid_actions, key)) with the pgx state as the root's embedding")
    parser.add_argument("--skip-games", action="store_true")
    args = parser.parse_args()
    ok = True
    for size in (2, 3):
        env = t.go_env(size)
        started = time.perf_counter()
        tally = t.all_positions(env, t.make_checker(env), t.Tally(env), jax.random.PRNGKey(size), chunk=min(4096, 3 ** (size * size)))
        ok &= report(f"every position of the {size}x{size} board, five variants", tally, started)
    env = t.go_env(4)
    check, tally, started = t.make_checker(env), t.Tally(env), time.perf_counter()
    if args.all_4x4:
        t.all_positions(env, check, tally, jax.random.PRNGKey(4), chunk=16384, variants=("play",))
        ok &= report("every position of the 4x4 board, in mid-game", tally, started)
        tally, started = t.Tally(env), time.perf_counter()
    for part in range(8):
        first = (3 ** 16 // 8) * part + 12345 * part
        t.all_positions(env, check, tally, jax.random.PRNGKey(40 + part), first=first, last=first + 8192, chunk=8192)
    ok &= report("eight slices of the 4x4 board, five variants", tally, started)
    # From here on a lane of the kernel owns more than one cell (boards of more than 32 cells).
    env = t.go_env(9)
    check, started = t.make_checker(env), time.perf_counter()
    tally = t.window_positions(env, check, t.Tally(env), jax.random.PRNGKey(9))
    ok &= report("every 3x3 patch at each of the 49 places of an empty 9x9 board, every action", tally, started)
    if not args.skip_games:
        for size, lanes, plies, pass_rate in ((9, 65536, 400, 0.02), (9, 16384, 160, 0.3), (8, 16384, 250, 0.05), (7, 16384, 250, 0.05),
                                              (6, 16384, 250, 0.05), (5, 2048, 200, 0.05), (3, 2048, 120, 0.05)):
            env = t.go_env(size)
            started = time.perf_counter()
            tally = t.random_play(env, t.make_checker(env), t.Tally(env), jax.random.PRNGKey(size * 100 + plies), lanes=lanes,
                                  plies=plies, pass_rate=pass_rate)
            ok &= report(f"random games on {size}x{size}, {plies} plies of {lanes:,} games, pass rate {pass_rate}", tally, started)
    if args.roots is not None:
        ok &= real_roots(args.roots)
    print("ALL LEAVES EQUAL" if ok else "SOME LEAVES DIFFER")
    return 0 if ok else 1


def real_roots(path):
    """Real positions: every action from each of them, and the same with the reached position already in the history."""
    from scacchi.dirichlet_mctx import RootFnOutput

    env = t.go_env(9)
    data = np.load(path)
    leaves = [jnp.asarray(data[f"leaf{i}"]) for i in range(len(data.files))]
    lanes = int(leaves[0].shape[0])
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), lanes))
    atoms = next(int(v.shape[-1]) for v in leaves if v.ndim == 3 and v.shape[:2] == (lanes, 82) and v.dtype == jnp.float32)
    template = (RootFnOutput(prior_logits=jnp.zeros((lanes, 82)), value=jnp.zeros((lanes, atoms)), action_values=jnp.zeros((lanes, 82, atoms)),
                             embedding=state, terminal_outcome=jnp.zeros((lanes,), jnp.int8), to_play=state.current_player),
                jnp.zeros((lanes, 82), bool), jax.random.PRNGKey(0))
    root, _, _ = jax.tree.unflatten(jax.tree.structure(template), leaves)
    state = root.embedding
    check, tally, started = t.make_checker(env), t.Tally(env), time.perf_counter()
    steps = int(env._game.max_termination_steps)
    for action in range(82):
        act = jnp.full((lanes,), action, jnp.int32)
        want, differing, counters = check(state, act)
        tally.add(differing, counters)
        row = jnp.clip(state._x.step_count, 0, steps - 1)
        reached = jnp.take_along_axis(want._x.hash_history, row[:, None, None], axis=1)[:, 0]
        earlier = jnp.maximum(row - 2, 0)   # two plies back: the same player's previous position
        planted = state.replace(_x=state._x._replace(hash_history=state._x.hash_history.at[jnp.arange(lanes), earlier].set(reached)))
        want, differing, counters = check(planted, act)
        tally.add(differing, counters)
    return report(f"{lanes:,} real 9x9 positions, every action, with and without a repetition planted", tally, started)


if __name__ == "__main__":
    raise SystemExit(main())
