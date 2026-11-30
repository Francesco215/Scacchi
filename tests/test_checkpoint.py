from pathlib import Path
from typing import Any

from flax import nnx
import jax
import numpy as np
import optax
import pytest

from scacchi import checkpoint
from scacchi.network import BoardlawDirichletNet
from scacchi.types import CheckpointingConfig, Config, RunConfig


def test_legacy_flat_checkpoint_config_loads_for_solved_baselines() -> None:
    config = checkpoint._load_checkpoint_config(
        {
            "env_id": "hex",
            "board_size": 5,
            "seed": 0,
            "max_num_iters": 300,
            "network": "boardlaw",
            "num_channels": 512,
            "num_layers": 8,
            "resnet_v2": True,
            "selfplay_batch_size": 1024,
            "num_simulations": 32,
            "max_num_steps": 256,
            "training_batch_size": 4096,
            "learning_rate": 1e-3,
            "log_interval": 1,
            "eval_interval": 0,
            "eval_batch_size": 64,
            "wandb_enabled": True,
            "wandb_project": "scacchi-az",
            "ckpt_max_to_keep": 3,
            "ckpt_save_interval_steps": 50,
            # Removed MoHex fields in the real baseline metadata are ignored.
            "mohex_max_memory": 207108864,
        }
    )

    assert config.env.id == "hex"
    assert config.env.board_size == 5
    assert config.model.network == "boardlaw"
    assert config.model.num_channels == 512
    assert config.model.num_layers == 8
    assert config.selfplay.search.kind == "gumbel"
    assert config.selfplay.search.gumbel.num_simulations == 32
    assert config.eval.interval == 0
    assert config.eval.batch_size == 64


def test_stored_training_flags_name_the_loop_they_used_to_select() -> None:
    def stored(training: dict[str, Any]) -> Config:
        return checkpoint._load_checkpoint_config({"env": {"id": "hex", "num_outcomes": 2}, "model": {"network": "aznet_binned"},
                                                   "selfplay": {"search": {"kind": "binned_thompson"}},
                                                   "eval": {"player_search": {"kind": "binned_thompson"}}, "training": training})

    assert stored({"lazy_minibatches": True, "last_step_diagnostics_only": True}).training.loop == "fast"
    assert stored({"lazy_minibatches": False, "last_step_diagnostics_only": False}).training.loop == "full"
    assert stored({}).training.loop == "full"
    with pytest.raises(ValueError, match="no longer a training loop"):
        stored({"lazy_minibatches": True, "last_step_diagnostics_only": False})

    for flags in ({"stratified_hex": True}, {"stratified_eval": True}, {"stratified_hex": False, "stratified_eval": True}):
        run = checkpoint._load_checkpoint_config({"env": {"id": "hex"}, "model": {"network": "aznet_dirichlet"}, "eval": dict(flags)})
        assert not hasattr(run.eval, "stratified")   # the flag is gone: Hex and Go are always evaluated balanced

    fast = {"lazy_minibatches": True, "last_step_diagnostics_only": True}
    hex_run = stored({**fast, "symmetry_rot180": True, "symmetry_epochs": 2})
    assert (hex_run.training.symmetry, hex_run.training.symmetry_epochs) == (True, 2)
    # a flag for the other game never applied
    ignored = stored({**fast, "symmetry_rot180": False, "symmetry_d4": True, "symmetry_epochs": 4})
    assert (ignored.training.symmetry, ignored.training.symmetry_epochs) == (False, 1)


def _stored_binned_run(env_id: str, selfplay: dict[str, Any], player: dict[str, Any]) -> Config:
    return checkpoint._load_checkpoint_config(
        {
            "env": {"id": env_id, "num_outcomes": 2},
            "model": {"network": "aznet_binned"},
            "selfplay": {"search": {"kind": "binned_thompson", "binned_thompson": selfplay}},
            "eval": {"player_search": {"kind": "binned_thompson", "binned_thompson": player}},
        }
    )


def test_stored_binned_options_name_the_search_they_used_to_select() -> None:
    """Before ``binned_thompson.kind`` a combination of options picked the search; a stored run keeps its search."""

    def kinds(env_id: str, selfplay: dict[str, Any], player: dict[str, Any]) -> tuple[str, str]:
        config = _stored_binned_run(env_id, selfplay, player)
        return str(config.selfplay.search.binned_thompson.kind), str(config.eval.player_search.binned_thompson.kind)

    # the first name of the option, and a config written before the graph search existed
    assert kinds("hex", {"backup_kernel": "fused"}, {"backup_kernel": "xla"}) == ("fused", "tree")
    assert kinds("hex", {"search_kernel": "auto"}, {"search_kernel": "xla"}) == ("fused", "tree")
    assert kinds("go_9x9", {"search_kernel": "auto"}, {"search_kernel": "cuda"}) == ("tree", "tree")
    # once graph_search existed, auto and xla meant the graph search unless it was turned off
    assert kinds("hex", {"search_kernel": "auto", "graph_search": None}, {"search_kernel": "xla", "graph_search": None}) == ("graph", "graph")
    assert kinds("hex", {"search_kernel": "auto", "graph_search": False}, {"search_kernel": "cuda", "graph_search": None}) == ("fused", "tree")
    assert kinds("hex", {"search_kernel": "xla", "graph_search": False, "single_tree_width": 4}, {"search_kernel": "xla", "graph_search": False}) == ("single_tree", "tree")

    fast = {"search_kernel": "fused", "graph_search": None, "fast_search": True, "subtree_reuse": True, "early_stop_evpi": 0.005}
    config = _stored_binned_run("hex", dict(fast), dict(fast))
    selfplay, player = config.selfplay.search.binned_thompson, config.eval.player_search.binned_thompson
    assert (selfplay.kind, selfplay.fast.subtree_reuse, selfplay.fast.early_stop_evpi) == ("fast", True, 0.005)
    assert (player.kind, player.fast.subtree_reuse, player.fast.early_stop_evpi) == ("fast", False, 0.005)

    go = _stored_binned_run("go_9x9", {"search_kernel": "cuda", "env_kernel": "cuda"}, {"search_kernel": "cuda"})
    assert (go.selfplay.search.binned_thompson.tree.backup_kernel, go.selfplay.search.binned_thompson.tree.env_kernel) == ("cuda", "cuda")
    wide = _stored_binned_run("hex", {"search_kernel": "auto", "graph_search": None, "single_tree_width": 4}, {"search_kernel": "auto", "graph_search": None})
    assert (wide.selfplay.search.binned_thompson.graph.width, wide.eval.player_search.binned_thompson.graph.width) == (4, 1)


def test_network_fields_drop_the_run_settings_that_do_not_describe_the_network() -> None:
    """A run's loss and search settings may be refused today; its network must still load."""
    stored = {
        "run": {"seed": 3},
        "env": {"id": "hex", "board_size": 10, "num_outcomes": 2},
        "model": {"network": "aznet_binned", "num_channels": 64, "num_layers": 4, "bins": {"count": 11}},
        "selfplay": {"search": {"kind": "binned_thompson", "binned_thompson": {"no_longer_an_option": 1}}},
        "eval": {"player_search": {"kind": "binned_thompson"}},
        "training": {
            "regularization": {"dirichlet_concentration_clip": 5.0},
            "losses": {"loss_mask_mode": "value", "value_outcome_weight": 1.0, "q_outcome_weight": 0.2},
        },
    }
    with pytest.raises(Exception):
        checkpoint._load_checkpoint_config(stored)

    config = checkpoint._load_checkpoint_config(checkpoint._network_fields(stored))

    assert (config.model.network, config.model.num_channels, config.model.num_layers) == ("aznet_binned", 64, 4)
    assert config.model.bins.count == 11
    assert (config.env.board_size, config.env.resolved_num_outcomes()) == (10, 2)
    assert config.training.regularization.dirichlet_concentration_clip == 5.0
    assert config.selfplay.search.kind == config.eval.player_search.kind == "binned_thompson"
    flat = {"env_id": "hex", "board_size": 8, "network": "aznet_dirichlet"}
    assert checkpoint._network_fields(flat) is flat


def test_nested_checkpoint_migrates_legacy_search_blocks_to_total_simulations() -> None:
    config = checkpoint._load_checkpoint_config(
        {
            "env": {"num_outcomes": 2},
            "model": {"network": "boardlaw_dirichlet"},
            "selfplay": {
                "search": {
                    "kind": "dirichlet_thompson",
                    "dirichlet_thompson": {
                        "num_simulations": 4,
                        "num_blocks": 16,
                        "kappa": 7.0,
                        "policy_samples": 8,
                        "posterior_policy_samples": 2,
                        "policy_sample_chunk_size": 2,
                        "posterior_policy_estimator": "prefix_cdf",
                        "prefix_cdf_half_width": 11,
                    },
                }
            },
        }
    )

    search = config.selfplay.search.dirichlet_thompson
    assert config.model.dirichlet_head_parameterization == "legacy"
    assert search.num_simulations == 64
    assert search.max_depth == 64
    assert search.posterior_update.kind == "numerical"
    assert search.posterior_update.numerical.kappa == 7.0
    assert search.posterior_update.numerical.fallback_policy_samples == 2
    assert (
        search.posterior_update.numerical.fallback_policy_sample_chunk_size
        == 2
    )
    assert search.posterior_update.numerical.half_width == 11


def test_nested_checkpoint_preserves_explicit_log_concentration_marker() -> None:
    config = checkpoint._load_checkpoint_config(
        {
            "env": {"num_outcomes": 2},
            "model": {
                "network": "boardlaw_dirichlet",
                "dirichlet_head_parameterization": "log_concentration",
                "dirichlet_initial_concentration": 3.0,
            },
        }
    )

    assert config.model.dirichlet_head_parameterization == "log_concentration"


def test_restore_rejects_legacy_state_for_direct_log_head() -> None:
    model = BoardlawDirichletNet(
        num_actions=2,
        observation_shape=(1, 1, 1),
        width=4,
        depth=1,
        rngs=nnx.Rngs(0),
    )
    optimizer = nnx.Optimizer(
        model,
        optax.sgd(0.1),
        wrt=nnx.Param,
    )
    rng_key = jax.random.PRNGKey(0)

    class FakeManager:
        def latest_step(self):
            return 0

        def restore(self, step, args):
            del step, args
            return {
                "model": nnx.state(model),
                "optimizer": nnx.state(optimizer),
                "rngs": {
                    "key": checkpoint._rng_key_to_checkpoint_value(rng_key)
                },
                "meta": {
                    "config": {
                        "env": {"id": "hex", "num_outcomes": 2},
                        "model": {"network": "boardlaw_dirichlet"},
                    },
                    "hours": 0.0,
                    "frames": 0,
                },
            }

    with pytest.raises(ValueError, match="not interchangeable"):
        checkpoint.restore(
            FakeManager(),
            model,
            optimizer,
            rng_key,
        )


def test_rng_key_checkpoint_value_is_host_numpy_array() -> None:
    rng_key = jax.random.PRNGKey(7)

    value = checkpoint._rng_key_to_checkpoint_value(rng_key)

    assert isinstance(value, np.ndarray)
    assert value.dtype == np.uint32
    np.testing.assert_array_equal(value, np.asarray([0, 7], dtype=np.uint32))


def test_rng_key_restore_returns_jax_key_with_template_dtype() -> None:
    template = jax.random.PRNGKey(0)
    value = np.asarray([123, 456], dtype=np.uint32)

    restored = checkpoint._rng_key_from_checkpoint_value(value, template)

    assert isinstance(restored, jax.Array)
    assert restored.dtype == template.dtype
    np.testing.assert_array_equal(np.asarray(jax.device_get(restored)), value)


def test_typed_rng_key_checkpoint_round_trip() -> None:
    rng_key = jax.random.key(7)

    value = checkpoint._rng_key_to_checkpoint_value(rng_key)
    restored = checkpoint._rng_key_from_checkpoint_value(value, rng_key)

    assert isinstance(value, np.ndarray)
    assert restored.dtype == rng_key.dtype
    assert jax.random.key_impl(restored) == jax.random.key_impl(rng_key)
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(restored)),
        np.asarray(jax.random.key_data(rng_key)),
    )


def test_build_checkpoint_manager_uses_multihost_orbax_options(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    class FakeCheckpointManager:
        def __init__(
            self,
            directory: Path,
            *,
            options: Any,
            item_names: tuple[str, ...],
        ) -> None:
            captured["directory"] = directory
            captured["options"] = options
            captured["item_names"] = item_names

    config = Config(
        run=RunConfig(max_num_iters=11),
        checkpointing=CheckpointingConfig(max_to_keep=3, save_interval_steps=7),
    )
    monkeypatch.setattr(checkpoint.jax, "process_count", lambda: 2)
    monkeypatch.setattr(checkpoint.ocp, "CheckpointManager", FakeCheckpointManager)

    manager = checkpoint.build_checkpoint_manager(config, tmp_path)

    assert isinstance(manager, FakeCheckpointManager)
    assert captured["directory"] == tmp_path
    assert captured["item_names"] == ("model", "optimizer", "rngs", "meta")

    options = captured["options"]
    assert options.max_to_keep == 3
    assert options.save_interval_steps == 7
    assert options.save_on_steps == frozenset()
    # Pod workers have private disks: process 0 saves alone, no collectives.
    assert options.single_host_load_and_broadcast is False
    assert options.enable_async_checkpointing is True
    assert options.multiprocessing_options.primary_host == 0
    assert options.multiprocessing_options.active_processes == {0}
    assert options.create is False


def test_build_checkpoint_manager_multihost_nonprimary_is_noop(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    config = Config(
        run=RunConfig(max_num_iters=11),
        checkpointing=CheckpointingConfig(max_to_keep=3, save_interval_steps=7),
    )
    monkeypatch.setattr(checkpoint.jax, "process_count", lambda: 2)
    monkeypatch.setattr(checkpoint.jax, "process_index", lambda: 1)

    def fail_if_constructed(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("non-primary processes must not build orbax managers")

    monkeypatch.setattr(checkpoint.ocp, "CheckpointManager", fail_if_constructed)

    manager = checkpoint.build_checkpoint_manager(config, tmp_path)
    assert isinstance(manager, checkpoint.NoOpCheckpointManager)


def test_zero_retention_builds_final_only_checkpoint_manager(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    class FakeCheckpointManager:
        def __init__(
            self,
            directory: Path,
            *,
            options: Any,
            item_names: tuple[str, ...],
        ) -> None:
            captured["directory"] = directory
            captured["options"] = options
            captured["item_names"] = item_names

    config = Config(
        run=RunConfig(max_num_iters=11),
        checkpointing=CheckpointingConfig(max_to_keep=0, save_interval_steps=7),
    )
    monkeypatch.setattr(checkpoint.ocp, "CheckpointManager", FakeCheckpointManager)

    manager = checkpoint.build_checkpoint_manager(config, tmp_path)

    assert isinstance(manager, FakeCheckpointManager)
    assert captured["directory"] == tmp_path
    assert captured["item_names"] == ("model", "optimizer", "rngs", "meta")
    assert captured["options"].max_to_keep == 1
