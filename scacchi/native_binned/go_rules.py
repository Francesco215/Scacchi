"""pgx Go's environment step as one CUDA kernel, returning what ``jax.vmap(env.step)`` returns leaf for leaf.

Nothing uses this by default. The rules themselves are in ``go_rules.cuh`` (plain functions, for a later
search-step kernel to share); this module builds the kernel around them and wraps it for a pgx ``State``.
The constants that are pgx's own (its Zobrist table, komi, the step limit, the illegal-move penalty) are
read from pgx when the step is made, not copied here.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from ._library import FLAGS, REPO, compute_capability, cuda_include, find_nvcc

HERE = Path(__file__).parent
SOURCES = [HERE / "go_rules_ffi.cu"]
HEADERS = [HERE / "go_rules.cuh"]
MAX_SIZE = 9
HISTORY = 8
PLANES = 2 * HISTORY + 1


def build() -> Path:
    nvcc = find_nvcc()
    arch = compute_capability()
    version = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout
    digest = hashlib.sha256()
    for part in (*(p.read_bytes() for p in (*SOURCES, *HEADERS)), version.encode(), arch.encode(), " ".join(FLAGS).encode()):
        digest.update(part)
    directory = REPO / "outputs" / "native_go" / digest.hexdigest()[:16]
    library = directory / "go_rules.so"
    if library.is_file():
        return library
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"go_rules.{os.getpid()}.so"
    command = [
        str(nvcc), *FLAGS, f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{jax.ffi.include_dir()}", f"-I{cuda_include(nvcc)}",
        *(str(source) for source in SOURCES), "-o", str(temporary),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError("go_rules build failed: " + " ".join(command) + "\n" + detail) from error
    (directory / "build.log").write_text(result.stderr)
    temporary.replace(library)
    return library


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    return ctypes.cdll.LoadLibrary(str(build()))


@lru_cache(maxsize=None)
def _target(symbol: str) -> str:
    name = "scacchi_" + symbol
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(_library(), symbol)), platform="CUDA", api_version=1)
    return name


def supports(env) -> bool:
    """Whether ``env`` is a pgx Go environment this kernel reproduces (boards of 2 to 9, eight boards of history)."""
    game = getattr(env, "_game", None)
    return (
        type(env).__module__ == "pgx.go"
        and game is not None
        and 2 <= int(game.size) <= MAX_SIZE
        and int(game.history_length) == HISTORY
    )


def make_native_step(env):
    """``step(state, action)`` for a batch of pgx Go states: the same leaves as ``jax.vmap(env.step)(state, action)``.

    That holds for a legal action on a state that has not ended, and for a state that has ended (which, as in
    pgx, does not move). After an illegal action pgx ends the game with a penalty and so does this; the leaves
    then agreed in every case compared (tests/test_go_rules.py, which includes every position of the boards up
    to 4x4), but pgx's result there depends on how JAX indexes out of range, so it is not part of the contract.
    """
    import pgx._src.games.go as pgx_go

    if not supports(env):
        raise ValueError("the native Go step needs a pgx Go environment with a board of 2 to 9 and eight boards of history")
    game = env._game
    size = int(game.size)
    cells = size * size
    steps = int(game.max_termination_steps)
    zobrist = jnp.asarray(pgx_go.ZOBRIST_BOARD, jnp.uint32)
    attributes = dict(size=np.int64(size), komi=np.float32(game.komi), penalty=np.float32(env._illegal_action_penalty))

    def step(state, action):
        x = state._x
        batch = int(action.shape[0])
        if x.hash_history.shape != (batch, steps, 2) or x.board.shape != (batch, cells):
            raise ValueError("the native Go step expects a batch of states of this environment")
        i32, u32, f32, pred = jnp.int32, jnp.uint32, jnp.float32, jnp.bool_
        layout = (
            jax.ShapeDtypeStruct((batch,), i32),                      # current_player
            jax.ShapeDtypeStruct((batch, size, size, PLANES), pred),  # observation
            jax.ShapeDtypeStruct((batch, 2), f32),                    # rewards
            jax.ShapeDtypeStruct((batch,), pred),                     # terminated
            jax.ShapeDtypeStruct((batch, cells + 1), pred),           # legal_action_mask
            jax.ShapeDtypeStruct((batch,), i32),                      # _step_count
            jax.ShapeDtypeStruct((batch,), i32),                      # step_count
            jax.ShapeDtypeStruct((batch, cells), i32),                # board
            jax.ShapeDtypeStruct((batch, HISTORY, cells), i32),       # board_history
            jax.ShapeDtypeStruct((batch, 2), i32),                    # num_captured
            jax.ShapeDtypeStruct((batch,), i32),                      # consecutive_pass_count
            jax.ShapeDtypeStruct((batch,), i32),                      # ko
            jax.ShapeDtypeStruct((batch,), pred),                     # is_psk
            jax.ShapeDtypeStruct((batch, steps, 2), u32),             # hash_history
        )
        out = jax.ffi.ffi_call(_target("ScacchiGoStep"), layout)(
            state.current_player.astype(i32), state.terminated.astype(pred), state.truncated.astype(pred),
            state.legal_action_mask.astype(pred), state._step_count.astype(i32), state._player_order.astype(i32),
            x.step_count.astype(i32), x.board.astype(i32), x.board_history.astype(i32), x.num_captured.astype(i32),
            x.consecutive_pass_count.astype(i32), x.ko.astype(i32), x.is_psk.astype(pred), x.hash_history.astype(u32),
            action.astype(i32), zobrist, **attributes,
        )
        return state.replace(
            current_player=out[0], observation=out[1], rewards=out[2], terminated=out[3], legal_action_mask=out[4],
            _step_count=out[5],
            _x=x._replace(step_count=out[6], board=out[7], board_history=out[8], num_captured=out[9],
                          consecutive_pass_count=out[10], ko=out[11], is_psk=out[12], hash_history=out[13]),
        )

    return step
