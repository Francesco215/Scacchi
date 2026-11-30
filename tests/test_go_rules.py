"""The native Go step against pgx: every leaf of ``jax.vmap(env.step)(state, action)`` must be the same bits.

The kernel is a port of pgx 2.6.0's rules, so the comparison is exhaustive where it can be (every position
of a small board, both colours to move, every action) and counts what happened: a comparison in which no
stone was captured, no ko arose or no game ended says nothing about those rules, so each test asserts that
the cases it is there for occurred.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

requires_gpu = pytest.mark.skipif(jax.default_backend() != "gpu", reason="the native Go step is a CUDA kernel")
COUNTERS = ("steps", "legal_moves", "illegal", "ended_before", "captures", "two_sided_captures", "merges", "ko", "repetition",
            "two_passes", "step_limit", "black_wins", "white_wins", "black_plays_first", "white_plays_first")


def go_env(size):
    import pgx.go

    return pgx.go.Go(size=size, komi=7.5)


def colourings(index, cells):
    """Board ``index`` of the 3^cells colourings: 0 empty, 1 black, -1 white (base-3 digits of the index)."""
    digits = (index[:, None] // (3 ** jnp.arange(cells, dtype=jnp.int32))) % 3
    return jnp.where(digits == 2, -1, digits).astype(jnp.int32)


def chain_ids(colours, size, longest=None):
    """pgx's board for a colouring: each stone holds (smallest cell of its chain + 1) * colour.
    `longest` bounds the stones in a chain when the caller knows it (fewer passes)."""
    cells = size * size
    big = cells + 1
    grid = colours.reshape((-1, size, size))
    ids = jnp.where(grid != 0, jnp.arange(1, cells + 1, dtype=jnp.int32).reshape((size, size)), big)
    for _ in range(cells if longest is None else longest):   # the smallest id travels one cell per pass
        padded_ids = jnp.pad(ids, ((0, 0), (1, 1), (1, 1)), constant_values=big)
        padded_grid = jnp.pad(grid, ((0, 0), (1, 1), (1, 1)))
        for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
            same = padded_grid[:, dy:dy + size, dx:dx + size] == grid
            ids = jnp.where((grid != 0) & same, jnp.minimum(ids, padded_ids[:, dy:dy + size, dx:dx + size]), ids)
    return jnp.where(grid != 0, ids * grid, 0).reshape((-1, cells)).astype(jnp.int32)


def make_states(env, key, board, step_count, passes, *, ended=None, cut_short=None):
    """pgx states on the given boards, with everything the step does not derive from the board drawn at random:
    the history planes, the captured counts, the earlier hashes and which player has which colour."""
    import pgx._src.games.go as pgx_go
    import pgx.go

    game = env._game
    lanes, cells = board.shape
    steps = int(game.max_termination_steps)
    k_history, k_captured, k_hashes, k_order = jax.random.split(key, 4)
    history = jax.random.randint(k_history, (lanes, int(game.history_length), cells), -1, 3, jnp.int32)
    hashes = jax.random.randint(k_hashes, (lanes, steps, 2), 1, 2**31 - 1, jnp.int32).astype(jnp.uint32)
    hashes = jnp.where(jnp.arange(steps)[None, :, None] < step_count[:, None, None], hashes, jnp.uint32(0))
    order = jnp.asarray([[0, 1], [1, 0]], jnp.int32)[jax.random.bernoulli(k_order, shape=(lanes,)).astype(jnp.int32)]
    x = pgx_go.GameState(
        step_count=step_count.astype(jnp.int32), board=board, board_history=history,
        num_captured=jax.random.randint(k_captured, (lanes, 2), 0, 50, jnp.int32),
        consecutive_pass_count=passes.astype(jnp.int32), ko=jnp.full((lanes,), -1, jnp.int32),
        is_psk=jnp.zeros((lanes,), jnp.bool_), hash_history=hashes,
    )
    ended = jnp.zeros((lanes,), jnp.bool_) if ended is None else ended
    mask = jnp.where(ended[:, None], True, jax.vmap(game.legal_action_mask)(x))
    return pgx.go.State(
        current_player=jnp.take_along_axis(order, (step_count % 2)[:, None].astype(jnp.int32), axis=1)[:, 0],
        observation=jax.vmap(lambda one: game.observe(one, one.color))(x), rewards=jnp.zeros((lanes, 2), jnp.float32),
        terminated=ended, truncated=jnp.zeros((lanes,), jnp.bool_) if cut_short is None else cut_short, legal_action_mask=mask,
        _step_count=step_count.astype(jnp.int32), _player_order=order, _x=x,
    )


def make_checker(env):
    """check(state, action) -> (pgx's next state, per-leaf count of lanes that differ, counters of what happened)."""
    from scacchi.native_binned import go_rules

    native = go_rules.make_native_step(env)
    reference = jax.vmap(env.step)
    cells, steps = int(env._game.size) ** 2, int(env._game.max_termination_steps)

    @jax.jit
    def check(state, action):
        want, got = reference(state, action), native(state, action)
        lanes = action.shape[0]
        differing = jnp.stack([jnp.sum(jnp.any((a != b).reshape((lanes, -1)), axis=1))
                               for a, b in zip(jax.tree.leaves(want), jax.tree.leaves(got), strict=True)])
        before, after = state._x, want._x
        colour = (before.step_count % 2)[:, None]
        live = ~(state.terminated | state.truncated)
        legal = live & jnp.take_along_axis(state.legal_action_mask, action[:, None], axis=1)[:, 0]
        played = legal & (action < cells)
        removed = jnp.sum(before.board != 0, axis=-1) + 1 - jnp.sum(after.board != 0, axis=-1)
        gained = jnp.take_along_axis(after.num_captured - before.num_captured, colour, axis=1)[:, 0]
        placed = jnp.abs(jnp.take_along_axis(after.board, jnp.clip(action, 0, cells - 1)[:, None], axis=1)[:, 0])
        finished = legal & want.terminated & ~after.is_psk
        black = jnp.where(state._player_order[:, 0] == 0, want.rewards[:, 0], want.rewards[:, 1])
        count = lambda flags: jnp.sum(flags.astype(jnp.int32))  # noqa: E731
        counters = jnp.stack([
            jnp.int32(lanes), count(legal), count(live & ~legal), count(~live),
            count(played & (removed > 0)), count(played & (gained > removed)), count(played & (placed != action + 1)),
            count(played & (after.ko >= 0)), count(legal & after.is_psk),
            count(legal & (after.consecutive_pass_count >= 2)), count(legal & (after.step_count >= steps)),
            count(finished & (black > 0)), count(finished & (black < 0)),
            count(state._player_order[:, 0] == 0), count(state._player_order[:, 0] == 1),
        ])
        return want, differing, counters

    return check


class Tally:
    """Adds up what the checker returns and names the leaves that differed."""

    def __init__(self, env):
        template = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
        self.names = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(template)[0]]
        self.differing = np.zeros(len(self.names), np.int64)
        self.counters = np.zeros(len(COUNTERS), np.int64)

    def add(self, differing, counters):
        self.differing += np.asarray(differing, np.int64)
        self.counters += np.asarray(counters, np.int64)

    def count(self, name):
        return int(self.counters[COUNTERS.index(name)])

    def mismatches(self):
        return {name: int(n) for name, n in zip(self.names, self.differing, strict=True) if n}

    def summary(self):
        return {name: int(n) for name, n in zip(COUNTERS, self.counters, strict=True)}


def all_positions(env, check, tally, key, *, first=0, last=None, chunk=4096, variants=("play", "repeat", "limit", "ended", "cut")):
    """Every colouring from `first` to `last` of the board, both colours to move, every action.

    play:   a position in mid-game; besides each action, a pass that follows a pass (so every position is scored).
    repeat: the same, with the hash of the position each action leads to already in the history.
    limit:  the same, on the last step before the step limit (so every action ends the game and is scored).
    ended:  the game was already over.
    cut:    the game was cut short without ending (pgx Go never does that itself, but its step allows for it).
    """
    size = int(env._game.size)
    cells, steps = size * size, int(env._game.max_termination_steps)
    last = 3 ** cells if last is None else last
    actions = jnp.arange(cells + 2, dtype=jnp.int32)   # every cell, the pass, and the pass after a pass

    @jax.jit
    def build(key, start, step_base, ended, cut_short):
        index = start + jnp.arange(chunk, dtype=jnp.int32)
        board = chain_ids(colourings(index, cells), size)
        lanes = chunk * 2 * (cells + 2)
        board = jnp.repeat(board, 2 * (cells + 2), axis=0)
        colour = jnp.tile(jnp.repeat(jnp.arange(2, dtype=jnp.int32), cells + 2), chunk)
        action = jnp.tile(actions, chunk * 2)
        passes = (action == cells + 1).astype(jnp.int32)
        valid = jnp.repeat(index < last, 2 * (cells + 2))
        state = make_states(env, key, board, step_base + colour, passes, ended=jnp.full((lanes,), ended),
                            cut_short=jnp.full((lanes,), cut_short))
        return state, jnp.minimum(action, cells), valid

    @jax.jit
    def plant(state, want):   # put the hash of the position each lane reached into an earlier row of its history
        row = jnp.clip(state._x.step_count, 0, steps - 1)
        reached = jnp.take_along_axis(want._x.hash_history, row[:, None, None], axis=1)
        return state.replace(_x=state._x._replace(hash_history=state._x.hash_history.at[:, 1].set(reached[:, 0])))

    for start in range(first, last, chunk):
        key, k = jax.random.split(key)
        for variant in variants:
            base = steps - 2 if variant == "limit" else 4
            state, action, valid = build(k, jnp.int32(start), jnp.int32(base), variant == "ended", variant == "cut")
            if not bool(valid.all()):   # the last chunk runs past the last colouring: repeat a valid lane there
                keep = np.flatnonzero(np.asarray(valid))
                pick = jnp.asarray(np.resize(keep, valid.shape[0]))
                state, action = jax.tree.map(lambda v: v[pick], state), action[pick]
            want, differing, counters = check(state, action)
            if variant == "repeat":
                want, differing, counters = check(plant(state, want), action)
            tally.add(differing, counters)
    return tally


def window_positions(env, check, tally, key, *, window=3, offsets=None, chunk=2048):
    """Every colouring of a `window` x `window` patch at each offset of an otherwise empty board, both colours to
    move, every action on the board. On a board of more than 32 cells a lane of the kernel owns several cells, which
    no enumeration of a small board reaches; this does, systematically, wherever the patch lies."""
    size = int(env._game.size)
    cells, patch = size * size, window * window
    total = 3 ** patch
    offsets = [(r, c) for r in range(size - window + 1) for c in range(size - window + 1)] if offsets is None else offsets
    actions = jnp.arange(cells + 2, dtype=jnp.int32)

    @jax.jit
    def build(key, start, row, col):
        index = jnp.minimum(start + jnp.arange(chunk, dtype=jnp.int32), total - 1)
        small = colourings(index, patch).reshape((chunk, window, window))
        colours = jnp.zeros((chunk, size, size), jnp.int32)
        colours = jax.lax.dynamic_update_slice(colours, small, (jnp.int32(0), row, col)).reshape((chunk, cells))
        board = jnp.repeat(chain_ids(colours, size, longest=patch), 2 * (cells + 2), axis=0)
        colour = jnp.tile(jnp.repeat(jnp.arange(2, dtype=jnp.int32), cells + 2), chunk)
        action = jnp.tile(actions, chunk * 2)
        state = make_states(env, key, board, 4 + colour, (action == cells + 1).astype(jnp.int32))
        return state, jnp.minimum(action, cells)

    for row, col in offsets:
        for start in range(0, total, chunk):
            key, k = jax.random.split(key)
            state, action = build(k, jnp.int32(start), jnp.int32(row), jnp.int32(col))
            _, differing, counters = check(state, action)
            tally.add(differing, counters)
    return tally


def random_play(env, check, tally, key, *, lanes, plies, pass_rate, illegal_rate=0.02):
    """Games of random moves from the empty board, checked at every ply; a finished game is stepped once more
    (pgx then leaves it alone) and replaced by a new one."""
    cells = int(env._game.size) ** 2
    init = jax.jit(jax.vmap(env.init))

    @jax.jit
    def choose(key, state):
        k_move, k_pass, k_any, k_illegal = jax.random.split(key, 4)
        stones = state.legal_action_mask.at[:, cells].set(False)
        move = jax.random.categorical(k_move, jnp.where(stones, 0.0, -1e9)).astype(jnp.int32)
        move = jnp.where(jnp.any(stones, axis=-1), move, cells)
        action = jnp.where(jax.random.uniform(k_pass, (lanes,)) < pass_rate, cells, move)
        anything = jax.random.randint(k_any, (lanes,), 0, cells + 1, jnp.int32)
        return jnp.where(jax.random.uniform(k_illegal, (lanes,)) < illegal_rate, anything, action)

    @jax.jit
    def renew(key, state, was_over):
        fresh = init(jax.random.split(key, lanes))
        return jax.tree.map(lambda new, old: jnp.where(was_over.reshape((lanes,) + (1,) * (new.ndim - 1)), new, old), fresh, state)

    key, k = jax.random.split(key)
    state = init(jax.random.split(k, lanes))
    for _ in range(plies):
        key, k_action, k_new = jax.random.split(key, 3)
        was_over = state.terminated
        want, differing, counters = check(state, choose(k_action, state))
        tally.add(differing, counters)
        state = renew(k_new, want, was_over)
    return tally


def test_pgx_version_is_the_one_ported():
    import pgx

    assert pgx.__version__ == "2.6.0", "go_rules.cuh is a port of pgx 2.6.0; reread pgx/_src/games/go.py before trusting it"


def test_chain_ids_follow_pgx_on_played_positions():
    """The boards the exhaustive test builds use the ids pgx itself assigns: check the helper on positions pgx played.

    Only legal play keeps a chain's id equal to its smallest cell plus one (an illegal stone on top of a chain's
    smallest cell leaves the rest of the chain with the old id), so the games here pass when no stone can be played."""
    env = go_env(5)
    step = jax.jit(jax.vmap(env.step))
    state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.PRNGKey(3), 512))
    key = jax.random.PRNGKey(4)
    captures = 0
    for _ in range(60):
        key, k = jax.random.split(key)
        stones = state.legal_action_mask.at[:, 25].set(False)
        action = jnp.where(jnp.any(stones, axis=-1), jax.random.categorical(k, jnp.where(stones, 0.0, -1e9)), 25).astype(jnp.int32)
        before = jnp.sum(state._x.board != 0, axis=-1)
        state = step(state, action)
        board = state._x.board
        captures += int(jnp.sum((jnp.sum(board != 0, axis=-1) < before + 1) & (action < 25) & ~state.terminated))
        np.testing.assert_array_equal(np.asarray(chain_ids(jnp.sign(board), 5)), np.asarray(board))
    assert captures > 100


@requires_gpu
@pytest.mark.parametrize("size", [2, 3])
def test_every_position_of_a_small_board(size):
    env = go_env(size)
    tally = all_positions(env, make_checker(env), Tally(env), jax.random.PRNGKey(size), chunk=min(4096, 3 ** (size * size)))
    assert tally.mismatches() == {}, tally.summary()
    assert tally.count("steps") >= 5 * 3 ** (size * size) * 2 * (size * size + 2)
    # On 2x2 no ko can arise and four points never beat the komi; everything else must have come up.
    for name in ("legal_moves", "illegal", "ended_before", "captures", "two_sided_captures", "merges", "repetition", "two_passes",
                 "step_limit", "white_wins", "black_plays_first", "white_plays_first") + (("ko", "black_wins") if size > 2 else ()):
        assert tally.count(name) > 0, (name, tally.summary())


@requires_gpu
def test_a_slice_of_every_4x4_position():
    """All 43 million 4x4 colourings take minutes (scripts/check_go_rules.py runs them, or SCACCHI_GO_EXHAUSTIVE=1 here);
    by default this takes evenly spaced slices of them."""
    env = go_env(4)
    check, tally = make_checker(env), Tally(env)
    total = 3 ** 16
    if os.environ.get("SCACCHI_GO_EXHAUSTIVE") == "1":
        all_positions(env, check, tally, jax.random.PRNGKey(4), chunk=16384, variants=("play",))
        assert tally.count("steps") >= total * 2 * 18
    else:
        for part in range(8):
            first = (total // 8) * part + 12345 * part
            all_positions(env, check, tally, jax.random.PRNGKey(40 + part), first=first, last=first + 8192, chunk=8192)
    assert tally.mismatches() == {}, tally.summary()
    for name in ("captures", "two_sided_captures", "merges", "ko", "two_passes", "black_wins", "white_wins"):
        assert tally.count(name) > 0, (name, tally.summary())


@requires_gpu
@requires_gpu
def test_every_3x3_patch_on_the_9x9_board_at_three_places():
    """Top-left corner, middle and bottom-right corner: the played and captured cells fall in each of a lane's
    three rounds over the board. scripts/check_go_rules.py does all 49 places."""
    env = go_env(9)
    tally = window_positions(env, make_checker(env), Tally(env), jax.random.PRNGKey(9), offsets=[(0, 0), (3, 4), (6, 6)])
    assert tally.mismatches() == {}, tally.summary()
    assert tally.count("steps") >= 3 * 3 ** 9 * 2 * 83
    for name in ("legal_moves", "illegal", "captures", "two_sided_captures", "merges", "ko", "two_passes", "white_wins"):
        assert tally.count(name) > 0, (name, tally.summary())


@requires_gpu
@pytest.mark.parametrize("size,plies,pass_rate", [(9, 260, 0.02), (9, 120, 0.3), (8, 200, 0.05), (7, 200, 0.05), (6, 200, 0.05),
                                                   (5, 200, 0.05), (3, 120, 0.05)])
def test_random_games(size, plies, pass_rate):
    env = go_env(size)
    tally = random_play(env, make_checker(env), Tally(env), jax.random.PRNGKey(size * 100 + plies), lanes=2048, plies=plies,
                        pass_rate=pass_rate)
    assert tally.mismatches() == {}, tally.summary()
    wanted = ["legal_moves", "illegal", "ended_before", "captures", "merges", "ko", "black_plays_first", "white_plays_first"]
    wanted += ["two_passes", "black_wins", "white_wins"] if pass_rate > 0.1 or size < 9 else ["step_limit", "two_sided_captures"]
    wanted += ["repetition"] if size <= 5 else []
    for name in wanted:
        assert tally.count(name) > 0, (name, tally.summary())


def test_env_kernel_option_is_checked():
    from scacchi.types import BinnedThompsonSearchConfig

    assert BinnedThompsonSearchConfig().env_kernel == "xla"
    assert BinnedThompsonSearchConfig(env_kernel="cuda").env_kernel == "cuda"
    with pytest.raises(ValueError, match="env_kernel must be xla or cuda"):
        BinnedThompsonSearchConfig(env_kernel="native")


def test_env_kernel_cuda_is_refused_outside_go():
    from scacchi.binned_search import make_binned_search
    from scacchi.envs import make_env
    from scacchi.types import BinnedThompsonSearchConfig, QSupervisionConfig

    with pytest.raises(ValueError, match="env_kernel=cuda needs pgx Go"):
        make_binned_search(make_env("hex", 5), lambda obs: None, BinnedThompsonSearchConfig(env_kernel="cuda"), QSupervisionConfig())


def test_env_kernel_cuda_is_refused_where_the_search_has_no_native_step():
    """The graph search and the single-tree search step with pgx, so the option must not pass silently there."""
    from scacchi.binned_search import make_binned_search
    from scacchi.envs import make_env
    from scacchi.types import BinnedThompsonSearchConfig, QSupervisionConfig

    env = make_env("go_9x9", None)
    for options in ({}, {"search_kernel": "xla"}, {"search_kernel": "cuda", "single_tree_width": 4}):
        config = BinnedThompsonSearchConfig(env_kernel="cuda", **options)
        with pytest.raises(ValueError, match="env_kernel=cuda needs the tree search"):
            make_binned_search(env, lambda obs: None, config, QSupervisionConfig())


@requires_gpu
def test_binned_search_returns_the_same_targets_with_the_native_step(monkeypatch):
    """The option only swaps the environment step inside the search, so everything the search returns is the same bits."""
    from scacchi import binned
    from scacchi.binned_search import make_binned_search
    from scacchi.envs import make_env
    from scacchi.native_binned import go_rules
    from scacchi.play_search import EvaluatorOutput
    from scacchi.types import BinConfig, BinnedThompsonSearchConfig, QSupervisionConfig, RootPolicySupport

    env = make_env("go_9x9", None)
    lanes, actions = 256, int(env.num_actions)
    support = jnp.asarray(binned.support(BinConfig(count=9)))
    k_logits, k_value, k_q, k_play, k_search = jax.random.split(jax.random.PRNGKey(21), 5)
    features = 9 * 9 * 17
    w_logits = 0.1 * jax.random.normal(k_logits, (features, actions))
    w_value = 0.1 * jax.random.normal(k_value, (features, 9))
    w_q = 0.1 * jax.random.normal(k_q, (features, actions * 9))

    def evaluator(obs):   # beliefs that depend on the position, so a wrong step would change the tree
        x = obs.reshape((obs.shape[0], features)).astype(jnp.float32)
        alpha_v = jax.nn.softmax(x @ w_value)
        alpha_q = jax.nn.softmax((x @ w_q).reshape((obs.shape[0], actions, 9)))
        return EvaluatorOutput(logits=x @ w_logits, value=2.0 * alpha_v @ support - 1.0, alpha_v=alpha_v, alpha_q=alpha_q, support=support)

    # Positions some forty plies into random games.
    step = jax.jit(jax.vmap(env.step))
    state = jax.jit(jax.vmap(env.init))(jax.random.split(k_play, lanes))
    for _ in range(40):
        k_play, k = jax.random.split(k_play)
        stones = state.legal_action_mask.at[:, actions - 1].set(False)
        move = jax.random.categorical(k, jnp.where(stones, 0.0, -1e9)).astype(jnp.int32)
        state = step(state, jnp.where(jnp.any(stones, axis=-1), move, actions - 1))

    stepped = []
    original = go_rules.make_native_step

    def recording(environment):
        native = original(environment)

        def native_step(states, action):
            stepped.append(action.shape)
            return native(states, action)

        return native_step

    monkeypatch.setattr(go_rules, "make_native_step", recording)
    results = {}
    for kernel in ("xla", "cuda"):
        config = BinnedThompsonSearchConfig(num_simulations=12, max_depth=12, search_kernel="cuda", env_kernel=kernel,
                                            root_policy_support=RootPolicySupport.search_evidence)
        results[kernel] = jax.jit(make_binned_search(env, evaluator, config, QSupervisionConfig()))(state, k_search)
        assert bool(stepped) == (kernel == "cuda")   # the native step was traced into the second search only
    paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(results["xla"])[0]]
    for name, a, b in zip(paths, jax.tree.leaves(results["xla"]), jax.tree.leaves(results["cuda"]), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)
    assert len(paths) >= 5 and len(np.unique(np.asarray(jax.tree.leaves(results["xla"])[0]))) > 1


def test_native_step_refuses_other_environments():
    import pgx

    from scacchi.native_binned import go_rules

    assert go_rules.supports(go_env(9)) and not go_rules.supports(pgx.make("hex"))
    with pytest.raises(ValueError, match="pgx Go environment"):
        go_rules.make_native_step(pgx.make("hex"))
    assert not go_rules.supports(go_env(13))
