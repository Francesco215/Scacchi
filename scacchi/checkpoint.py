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
    run_name = f"{config.env.id}_bs{board_size}_{config.model.network}_c{config.model.num_channels}_l{config.model.num_layers}_seed{config.run.seed}"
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


_FAST_SEARCH_OPTIONS = (
    "subtree_reuse", "position_cache", "early_stop_prob", "early_stop_evpi", "min_stop_nodes", "playout_cap_prob",
    "fast_simulations",
)
_OLD_BINNED_SEARCH_OPTIONS = (
    "search_kernel", "backup_kernel", "graph_search", "single_tree_width", "fast_search", "fused_cohorts",
    "merge_transpositions", "env_kernel", *_FAST_SEARCH_OPTIONS,
)


def _migrate_binned_search(settings: dict[str, Any], *, hex_env: bool, selfplay: bool) -> None:
    """Name the search that a stored run's flat binned options used to select.

    Before ``binned_thompson.kind`` the search was picked by a combination of options, in this order:
    the graph search, the single-tree search, the fast Hex search, then the fused or the tree search
    by ``search_kernel``. ``auto`` picked the fused search on Hex and the CUDA backup on other games.
    A stored config without a ``graph_search`` key was written before the graph search existed, where
    ``auto`` and ``xla`` meant a tree. Evaluation never kept a subtree or capped playouts.
    """
    if "kind" in settings or not any(option in settings for option in _OLD_BINNED_SEARCH_OPTIONS):
        return
    earlier_name = settings.pop("backup_kernel", None)
    kernel = settings.pop("search_kernel", None) or earlier_name or "auto"
    has_graph_search = "graph_search" in settings
    graph_search = settings.pop("graph_search", None)
    width = settings.pop("single_tree_width", None)
    fast_search = bool(settings.pop("fast_search", False))
    cohorts = settings.pop("fused_cohorts", 1)
    merge_transpositions = settings.pop("merge_transpositions", True)
    env_kernel = settings.pop("env_kernel", "xla")
    fast = {option: settings.pop(option) for option in _FAST_SEARCH_OPTIONS if option in settings}
    if not selfplay:
        fast["subtree_reuse"] = False
        fast["playout_cap_prob"] = 1.0

    uses_graph = graph_search if graph_search is not None else (has_graph_search and kernel in {"auto", "xla"})
    cuda_backup = "xla" if kernel == "xla" else "cuda"
    if uses_graph:
        kind = "graph"
    elif width is not None:
        kind = "single_tree"
    elif fast_search:
        kind = "fast"
    elif kernel == "fused" or (kernel == "auto" and hex_env):
        kind = "fused"
    else:
        kind = "tree"
    settings.update(
        kind=kind,
        graph={"width": 1 if width is None else width, "merge_transpositions": merge_transpositions},
        single_tree={"width": 1 if width is None else width, "backup_kernel": cuda_backup},
        tree={"backup_kernel": cuda_backup, "env_kernel": env_kernel},
        fused={"cohorts": cohorts},
        fast=fast,
    )


def _migrate_training_loop(training: dict[str, Any]) -> None:
    """Name the training loop that a stored run's two flags used to select.

    ``lazy_minibatches`` and ``last_step_diagnostics_only`` were only ever set together, and together
    they are ``loop: fast``. One without the other has no equivalent and is refused, not approximated.
    """
    if "loop" in training or not ({"lazy_minibatches", "last_step_diagnostics_only"} & training.keys()):
        return
    lazy = bool(training.pop("lazy_minibatches", False))
    last_step = bool(training.pop("last_step_diagnostics_only", False))
    if lazy != last_step:
        raise ValueError(
            "the stored run set only one of training.lazy_minibatches and training.last_step_diagnostics_only; "
            "that combination is no longer a training loop"
        )
    training["loop"] = "fast" if lazy else "full"


def _migrate_training_symmetry(training: dict[str, Any], env_id: str) -> None:
    """Name the symmetry that a stored run's two flags applied.

    ``symmetry_d4`` applied on Go and ``symmetry_rot180`` on Hex; a flag for the other game did nothing.
    """
    if "symmetry" in training or not ({"symmetry_rot180", "symmetry_d4"} & training.keys()):
        return
    rot180 = bool(training.pop("symmetry_rot180", False))
    d4 = bool(training.pop("symmetry_d4", False))
    if d4 and (env_id == "go" or env_id.startswith("go_")):
        training["symmetry"] = "d4"
    elif rot180 and env_id == "hex":
        training["symmetry"] = "rot180"
    else:
        training["symmetry"] = "none"
        training["symmetry_epochs"] = 1


def _load_checkpoint_config(raw: dict[str, Any]) -> Config:
    """Load current or pre-nested-schema checkpoint metadata.

    The solved Hex baselines were produced before runtime configuration was
    split into nested sections.  Keep that compatibility local to checkpoint
    loading so flat user configs remain an error.
    """
    if "model" in raw or "env" in raw or "run" in raw:
        # Checkpoints written by the reset-per-block API stored a per-block
        # simulation count and a block count.  The replacement search owns one
        # persistent tree, so migrate that historical product at this I/O
        # boundary instead of retaining ``num_blocks`` in the public config.
        migrated = copy.deepcopy(raw)
        model_config = migrated.get("model")
        if isinstance(model_config, dict):
            network = str(model_config.get("network", ""))
            if network.endswith("_dirichlet"):
                model_config.setdefault(
                    "dirichlet_head_parameterization",
                    "legacy",
                )

        hex_env = (migrated.get("env") or {}).get("id") == "hex"
        stored_eval = migrated.get("eval")
        if isinstance(stored_eval, dict) and "stratified" not in stored_eval and ({"stratified_hex", "stratified_eval"} & stored_eval.keys()):
            # one option under two names; either turned stratified evaluation on
            stored_eval["stratified"] = bool(stored_eval.pop("stratified_hex", False)) | bool(stored_eval.pop("stratified_eval", False))
        if isinstance(migrated.get("training"), dict):
            _migrate_training_loop(migrated["training"])
            _migrate_training_symmetry(migrated["training"], str((migrated.get("env") or {}).get("id") or ""))

        def migrate_search(search: Any, *, selfplay: bool = False) -> None:
            if not isinstance(search, dict):
                return
            settings = search.get("dirichlet_thompson")
            if isinstance(settings, dict):
                blocks = settings.pop("num_blocks", None)
                if blocks is not None:
                    settings["num_simulations"] = int(
                        settings.get("num_simulations", 32)
                    ) * int(blocks)
                # Native categorical search has one prior-mixing kappa.  Old
                # leaf/terminal constants never represented this quantity;
                # the implementation used the app.js default of four.
                settings.pop("constants", None)
                settings.pop("categorical_draw_rule", None)

                root_samples = settings.pop(
                    "policy_samples",
                    32,
                )
                root_chunk_size = settings.pop(
                    "policy_sample_chunk_size",
                    32,
                )

                posterior_update = settings.get("posterior_update")
                posterior_update_kind = (
                    posterior_update.get("kind")
                    if isinstance(posterior_update, dict)
                    else None
                )
                current_posterior_update = (
                    isinstance(posterior_update, dict)
                    and posterior_update_kind in {"monte_carlo", "numerical"}
                    and isinstance(
                        posterior_update.get(posterior_update_kind),
                        dict,
                    )
                )
                if not current_posterior_update:
                    flat_update = (
                        posterior_update
                        if isinstance(posterior_update, dict)
                        else {}
                    )
                    kappa = settings.pop(
                        "kappa",
                        flat_update.pop("kappa", 4.0),
                    )
                    policy_samples = settings.pop(
                        "posterior_policy_samples",
                        flat_update.pop("policy_samples", None),
                    )
                    if policy_samples is None:
                        policy_samples = max(
                            1,
                            int(root_samples),
                        )
                    chunk_size = flat_update.pop(
                        "policy_sample_chunk_size",
                        root_chunk_size,
                    )
                    estimator = settings.pop(
                        "posterior_policy_estimator",
                        flat_update.pop("estimator", "winner_mc"),
                    )
                    numerical: dict[str, Any] = {
                        "kappa": kappa,
                        "fallback_policy_samples": policy_samples,
                        "fallback_policy_sample_chunk_size": chunk_size,
                    }
                    for old_name, new_name in (
                        ("prefix_cdf_half_width", "half_width"),
                        ("prefix_cdf_tail_scale", "tail_scale"),
                        ("prefix_cdf_min_half_range", "min_half_range"),
                        ("prefix_cdf_max_half_range", "max_half_range"),
                    ):
                        value = settings.pop(
                            old_name,
                            flat_update.pop(old_name, None),
                        )
                        if value is not None:
                            numerical[new_name] = value
                    settings["posterior_update"] = {
                        "kind": (
                            "numerical"
                            if estimator == "prefix_cdf"
                            else "monte_carlo"
                        ),
                        "monte_carlo": {
                            "kappa": kappa,
                            "policy_samples": policy_samples,
                            "policy_sample_chunk_size": chunk_size,
                        },
                        "numerical": numerical,
                    }
            binned_thompson = search.get("binned_thompson")
            if isinstance(binned_thompson, dict):
                _migrate_binned_search(binned_thompson, hex_env=hex_env, selfplay=selfplay)
            gumbel = search.get("gumbel")
            if isinstance(gumbel, dict):
                for stale in (
                    "constants",
                    "policy_sample_chunk_size",
                    "completed_q_value_scale",
                    "completed_q_rescale_values",
                ):
                    gumbel.pop(stale, None)

        migrate_search(migrated.get("search"))
        selfplay = migrated.get("selfplay")
        if isinstance(selfplay, dict):
            migrate_search(selfplay.get("search"), selfplay=True)
        eval_config = migrated.get("eval")
        if isinstance(eval_config, dict):
            migrate_search(eval_config.get("player_search"))
            migrate_search(eval_config.get("baseline_search"))
        return load_config(OmegaConf.create(migrated))

    legacy_sections: dict[str, dict[str, Any]] = {
        "run": {
            "seed": raw.get("seed", 0),
            "max_num_iters": raw.get("max_num_iters", 400),
        },
        "env": {
            "id": raw.get("env_id", "go_9x9"),
            "board_size": raw.get("board_size"),
        },
        "model": {
            "network": raw.get("network", "aznet"),
            "num_channels": raw.get("num_channels", 128),
            "num_layers": raw.get("num_layers", 6),
            "resnet_v2": raw.get("resnet_v2", True),
        },
        "selfplay": {
            "batch_size": raw.get("selfplay_batch_size", 1024),
            "max_num_steps": raw.get("max_num_steps", 256),
            "search": {
                "kind": "gumbel",
                "gumbel": {
                    "num_simulations": raw.get("num_simulations", 32),
                },
            },
        },
        "training": {
            "batch_size": raw.get("training_batch_size", 4096),
            "learning_rate": raw.get("learning_rate", 0.001),
        },
        "eval": {
            "interval": raw.get("eval_interval", 5),
            "batch_size": raw.get("eval_batch_size", 16),
        },
        "logging": {
            "interval": raw.get("log_interval", 1),
            "wandb": {
                "enabled": raw.get("wandb_enabled", True),
                "project": raw.get("wandb_project", "scacchi-az"),
            },
        },
        "checkpointing": {
            "max_to_keep": raw.get("ckpt_max_to_keep", 3),
            "save_interval_steps": raw.get("ckpt_save_interval_steps", 50),
        },
    }
    if str(legacy_sections["model"]["network"]).endswith("_dirichlet"):
        legacy_sections["model"]["dirichlet_head_parameterization"] = "legacy"
    legacy_q_losses = {
        name: raw[name]
        for name in ("q_loss_weight_mode", "q_dir_kl_reduction")
        if name in raw
    }
    if legacy_q_losses:
        legacy_sections["training"]["losses"] = legacy_q_losses
    return load_config(OmegaConf.create(legacy_sections))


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
    checkpoint_config = _load_checkpoint_config(meta["config"])
    checkpoint_parameterization = str(
        checkpoint_config.model.dirichlet_head_parameterization
    )
    model_parameterization = getattr(
        model,
        "dirichlet_head_parameterization",
        None,
    )
    if (
        model_parameterization is not None
        and str(model_parameterization) != checkpoint_parameterization
    ):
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
    if not ("model" in raw or "env" in raw or "run" in raw):
        return raw  # pre-nested schema, migrated whole by _load_checkpoint_config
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
