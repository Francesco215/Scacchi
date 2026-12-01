from pathlib import Path
from typing import Any

from flax import nnx
import jax
import numpy as np
import optax
import pytest

from scacchi import checkpoint
from scacchi.network import BoardlawDirichletNet
from scacchi.types import BoardlawDirichletConfig, CheckpointingConfig, Config, RunConfig


def test_network_fields_drop_the_run_settings_that_do_not_describe_the_network() -> None:
    """A run's loss and search settings may be refused today; its network must still load."""
    stored = {
        "run": {"seed": 3},
        "env": {"id": "hex", "board_size": 10, "num_outcomes": 2},
        "model": {"network": "aznet_binned", "aznet_binned": {"channels": 64, "blocks": 4, "bins": {"count": 11}}},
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

    assert (config.model.network, config.model.aznet_binned.channels, config.model.aznet_binned.blocks) == ("aznet_binned", 64, 4)
    assert config.model.aznet_binned.bins.count == 11
    assert (config.env.board_size, config.env.resolved_num_outcomes()) == (10, 2)
    assert config.training.regularization.dirichlet_concentration_clip == 5.0
    assert config.selfplay.search.kind == config.eval.player_search.kind == "binned_thompson"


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


def test_restore_rejects_legacy_state_for_direct_log_head() -> None:
    model = BoardlawDirichletNet(BoardlawDirichletConfig(channels=4, blocks=1), 2, (1, 1, 1), num_outcomes=2, dirichlet_concentration_clip=8.0, rngs=nnx.Rngs(0))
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
                        "model": {"network": "boardlaw_dirichlet", "boardlaw_dirichlet": {"dirichlet_head": {"parameterization": "legacy"}}},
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
