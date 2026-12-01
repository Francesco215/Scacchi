"""Orbax checkpoint manager for Scacchi — save/restore/from_pretrained."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from types import TracebackType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from omegaconf import OmegaConf
import pgx
from flax import nnx

from .network import build_model
from .types import Config, config_to_dict, load_config


def _suppress_orbax_logs() -> None:
    """Keep Orbax checkpoint internals from spamming INFO logs."""
    logging.getLogger("absl").setLevel(logging.WARNING)
    logging.getLogger("orbax").setLevel(logging.WARNING)

    try:
        from absl import logging as absl_logging
    except ImportError:
        return

    absl_logging.set_verbosity(absl_logging.WARNING)


class NoOpCheckpointManager(ocp.CheckpointManager):
    """Drops all saves on non-primary distributed workers."""

    def __init__(self, directory: Path, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._directory: Path = directory

    @property
    def directory(self) -> Path:
        return self._directory

    def __enter__(self) -> NoOpCheckpointManager:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback

    def latest_step(self) -> int | None:
        return None

    def should_save(self, step: int) -> bool:
        del step
        return False

    def save(self, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return False

    def wait_until_finished(self) -> None:
        return None


def _checkpoint_manager_options(
    *,
    max_to_keep: int | None = None,
    save_interval_steps: int = 1,
    save_on_steps: tuple[int, ...] | None = None,
    read_only: bool = False,
    primary_only: bool = False,
) -> ocp.CheckpointManagerOptions:
    is_multihost = jax.process_count() > 1
    primary_saves_alone = primary_only and is_multihost
    # Pod workers have private disks: process 0 saves without collective calls.
    # The caller pre-creates its directory and uses NoOpCheckpointManager elsewhere.
    return ocp.CheckpointManagerOptions(
        max_to_keep=max_to_keep,
        save_interval_steps=save_interval_steps,
        save_on_steps=save_on_steps,
        single_host_load_and_broadcast=is_multihost and not primary_saves_alone,
        enable_async_checkpointing=True,
        multiprocessing_options=ocp.options.MultiprocessingOptions(
            primary_host=0,
            active_processes={0} if primary_saves_alone else None,
        ),
        create=not primary_saves_alone,
        read_only=read_only,
    )


def resolve_checkpoint_directory(config: Config, root: Path) -> Path:
    """Resolve an explicit or generated checkpoint path against the run root."""
    if config.checkpointing.directory is not None:
        return (root / config.checkpointing.directory).resolve()
    board_size = "none" if config.env.board_size is None else str(config.env.board_size)
    network = config.model.active()
    run_name = f"{config.env.id}_bs{board_size}_{config.model.network}_c{network.channels}_l{network.blocks}_seed{config.run.seed}"
    return (root / "checkpoints" / run_name).resolve()


def build_checkpoint_manager(
    config: Config,
    ckpt_dir: Path,
) -> ocp.CheckpointManager:
    _suppress_orbax_logs()
    options = _checkpoint_manager_options(
        max_to_keep=(
            1
            if config.checkpointing.max_to_keep == 0
            else config.checkpointing.max_to_keep
        ),
        save_interval_steps=config.checkpointing.save_interval_steps,
        primary_only=True,
    )
    item_names = ("model", "optimizer", "rngs", "meta")
    if jax.process_count() > 1 and jax.process_index() != 0:
        # Pod workers have private local disks: only process 0 saves (its
        # manager uses active_processes={0}); the rest must not construct a
        # real manager or orbax raises on the subset barrier. Note multihost
        # RESUME from these checkpoints requires shared storage.
        return NoOpCheckpointManager(ckpt_dir)
    return ocp.CheckpointManager(ckpt_dir, options=options, item_names=item_names)


def _rng_key_to_checkpoint_value(rng_key: jax.Array) -> np.ndarray:
    key_data = rng_key
    if jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
        key_data = jax.random.key_data(rng_key)
    return np.asarray(jax.device_get(key_data))


def _rng_key_from_checkpoint_value(value: Any, template: jax.Array) -> jax.Array:
    if jax.dtypes.issubdtype(template.dtype, jax.dtypes.prng_key):
        key_data = jnp.asarray(value, dtype=jnp.uint32)
        return jax.random.wrap_key_data(
            key_data,
            impl=jax.random.key_impl(template),
        )
    return jnp.asarray(value, dtype=template.dtype)


def _load_checkpoint_config(raw: dict[str, Any]) -> Config:
    """Parse the configuration stored with a checkpoint. It has to be in the current schema: nothing is translated."""
    return load_config(OmegaConf.create(raw))


def maybe_save(
    manager: ocp.CheckpointManager,
    step: int,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    rng_key: jax.Array,
    config: Config,
    hours: float,
    frames: int,
    *,
    force: bool = False,
) -> None:
    if not force and config.checkpointing.max_to_keep == 0:
        return
    if not force and not manager.should_save(step):
        return
    meta: dict[str, Any] = {
        "config": config_to_dict(config),
        "step": step,
        "hours": hours,
        "frames": frames,
    }
    save_args = ocp.args.Composite(
        model=ocp.args.StandardSave(nnx.state(model)),
        optimizer=ocp.args.StandardSave(nnx.state(optimizer)),
        rngs=ocp.args.StandardSave({"key": _rng_key_to_checkpoint_value(rng_key)}),
        meta=ocp.args.JsonSave(meta),
    )
    manager.save(step, args=save_args, force=force)


def config_from_checkpoint(checkpoint_path: str | Path) -> Config:
    """Load the runtime configuration stored with the latest checkpoint."""

    _suppress_orbax_logs()
    checkpoint_path = Path(checkpoint_path).resolve()
    options = _checkpoint_manager_options(read_only=True)
    with ocp.CheckpointManager(str(checkpoint_path), options=options) as manager:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")
        restored = manager.restore(
            step,
            args=ocp.args.Composite(meta=ocp.args.JsonRestore()),
        )
    return _load_checkpoint_config(restored["meta"]["config"])


def restore(
    manager: ocp.CheckpointManager,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    rng_key: jax.Array,
) -> tuple[int, jax.Array, float, int]:
    """Restore in-place; returns (start_iter, rng_key, hours, frames)."""
    step = manager.latest_step()
    if step is None:
        print("No checkpoint found, starting from scratch.")
        return 0, rng_key, 0.0, 0

    restored = manager.restore(
        step,
        args=ocp.args.Composite(
            model=ocp.args.StandardRestore(nnx.state(model)),
            optimizer=ocp.args.StandardRestore(nnx.state(optimizer)),
            rngs=ocp.args.StandardRestore(
                {"key": _rng_key_to_checkpoint_value(rng_key)}
            ),
            meta=ocp.args.JsonRestore(),
        ),
    )
    meta = restored["meta"]
    checkpoint_head = _load_checkpoint_config(meta["config"]).model.dirichlet_head()
    checkpoint_parameterization = None if checkpoint_head is None else str(checkpoint_head.parameterization)
    model_parameterization = getattr(model, "dirichlet_head_parameterization", None)
    if checkpoint_parameterization is not None and model_parameterization is not None and str(model_parameterization) != checkpoint_parameterization:
        raise ValueError(
            "refusing to restore a Dirichlet checkpoint with concentration "
            f"parameterization {checkpoint_parameterization!r} into a model "
            f"using {str(model_parameterization)!r}; the raw concentration "
            "head coordinates are not interchangeable"
        )
    nnx.update(model, restored["model"])
    nnx.update(optimizer, restored["optimizer"])
    rng_key = _rng_key_from_checkpoint_value(restored["rngs"]["key"], rng_key)
    print(f"Restored checkpoint from step {step}.")
    return step + 1, rng_key, float(meta["hours"]), int(meta["frames"])


def _network_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """The part of a stored run config that ``build_model`` reads.

    A checkpoint stores the whole config of the run that wrote it, but its network depends only on the
    model section, the environment and ``training.regularization``. The loss and the search of that run
    say nothing about the network, and later code may refuse them, so they are left at their defaults.
    The search kind stays because ``Config`` ties a binned or Dirichlet network to its kind of search.
    """
    kept = {section: copy.deepcopy(raw[section]) for section in ("model", "env") if section in raw}
    regularization = (raw.get("training") or {}).get("regularization")
    if regularization is not None:
        kept["training"] = {"regularization": copy.deepcopy(regularization)}
    for section, search in (("selfplay", "search"), ("eval", "player_search")):
        kind = ((raw.get(section) or {}).get(search) or {}).get("kind")
        if kind is not None:
            kept[section] = {search: {"kind": kind}}
    return kept


def from_pretrained(
    checkpoint_path: str,
    env: pgx.Env,
    rngs: nnx.Rngs | None = None,
) -> nnx.Module:
    """Load a model from a checkpoint directory (no optimizer required).

    Only the network is rebuilt, from the fields of the stored config that describe it, so a run whose
    loss or search settings are no longer accepted can still be loaded, for example as an opponent.
    Resuming a run goes through ``restore`` and still validates the whole stored config.
    """
    _suppress_orbax_logs()
    if rngs is None:
        rngs = nnx.Rngs(0)
    checkpoint_path = str(Path(checkpoint_path).resolve())

    options = _checkpoint_manager_options(read_only=True)
    with ocp.CheckpointManager(checkpoint_path, options=options) as manager:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")

        meta_restored = manager.restore(
            step, args=ocp.args.Composite(meta=ocp.args.JsonRestore())
        )
        config = _load_checkpoint_config(_network_fields(meta_restored["meta"]["config"]))
        model = build_model(
            config,
            num_actions=env.num_actions,
            observation_shape=env.observation_shape,
            rngs=rngs,
        )
        restored = manager.restore(
            step,
            args=ocp.args.Composite(model=ocp.args.StandardRestore(nnx.state(model))),
        )

    nnx.update(model, restored["model"])
    return model
