"""Tests for Go 9x9 binary 1D binned beliefs, D_4 symmetry, stratified eval, and go9_kataconv config."""

from __future__ import annotations

from pathlib import Path

from flax import nnx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scacchi.envs import make_env
from scacchi.loss import Sample
from scacchi.network import build_model
from scacchi.pipeline import _apply_d4_symmetry, _d4_action_tables, build_optimizer, make_training_iteration
from scacchi.play import PlayerOutput, play_eval
from scacchi.types import load_config


def test_go9_binned_config_selects_binary_outcomes():
    cfg_dir = str(Path(__file__).parents[1] / "scacchi" / "configs")
    with hydra.initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = hydra.compose(config_name="go9_kataconv")
    config = load_config(cfg)
    assert config.env.id == "go_9x9"
    assert config.env.resolved_num_outcomes() == 2
    assert config.model.network == "aznet_kata_conv"
    assert config.model.bins.count == 9
    assert config.training.symmetry_d4 is True
    assert config.eval.stratified_eval is True
    assert config.eval.baseline == "pgx"
    assert config.eval.baseline_id == "go_9x9_v0"


def test_go9_sm120_recipe_uses_signed_int8_for_updates_and_search():
    cfg_dir = str(Path(__file__).parents[1] / "scacchi" / "configs")
    with hydra.initialize_config_dir(version_base=None, config_dir=cfg_dir):
        config = load_config(hydra.compose(config_name="go9_katatf_sm120"))

    assert config.model.transformer_training_kernel == "int8"
    assert config.selfplay.search.binned_thompson.network_kernel == "int8"
    assert config.eval.player_search.binned_thompson.network_kernel == "int8"
    assert config.training.learning_rate == 5e-5


def test_go9_d4_dihedral_equivariance_on_env_and_sample():
    env = make_env("go_9x9")
    side = 9
    cells = side * side
    perm, inv_perm = _d4_action_tables(side)

    # Play 20 random legal moves (including board moves + occasional pass) in parallel across all 8 symmetries.
    step_fn = jax.jit(jax.vmap(env.step))
    base_state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.PRNGKey(0), 8))
    sym_states = [base_state for _ in range(8)]
    last_actions = jnp.full((8,), cells, dtype=jnp.int32)
    for step in range(20):
        logits = jnp.where(base_state.legal_action_mask, 0.0, -1e9)
        act = jax.random.categorical(jax.random.PRNGKey(100 + step), logits).astype(jnp.int32)
        if step == 10:
            # Force pass on half the rows to verify pass invariance!
            act = jnp.where(jnp.arange(8) < 4, jnp.int32(cells), act)
        last_actions = act
        base_state = step_fn(base_state, act)
        for g in range(8):
            act_g = jnp.where(act < cells, inv_perm[g, jnp.minimum(act, cells - 1)], act)
            sym_states[g] = step_fn(sym_states[g], act_g)

    # Build a synthetic Sample from base_state with one-hot policy on last_actions and verify _apply_d4_symmetry!
    pol = jax.nn.one_hot(last_actions, cells + 1, dtype=jnp.float32)
    bq = jax.nn.one_hot(last_actions, cells + 1, dtype=jnp.float32)[:, :, None] * jnp.arange(9, dtype=jnp.float32)
    sample = Sample(
        obs=base_state.observation,
        policy_tgt=pol,
        value_tgt=jnp.zeros((8,), dtype=jnp.float32),
        played_action=last_actions,
        policy_mask=base_state.legal_action_mask,
        value_mask=jnp.ones((8,), dtype=jnp.bool_),
        beta_Q_target=bq,
        beta_V_target=jnp.full((8, 9), 1.0 / 9.0, dtype=jnp.float32),
        q_supervised_pair_mask=base_state.legal_action_mask,
        q_pair_weight=base_state.legal_action_mask.astype(jnp.float32),
    )

    for g in range(8):
        sym_ids = jnp.full((8,), g, dtype=jnp.int32)
        out = _apply_d4_symmetry(sample, sym_ids, side)
        assert bool(jnp.array_equal(out.obs, sym_states[g].observation)), f"obs mismatch for D4 g={g}"
        assert bool(jnp.array_equal(out.policy_mask, sym_states[g].legal_action_mask)), f"legal mask mismatch g={g}"
        expected_act = jnp.where(last_actions < cells, inv_perm[g, jnp.minimum(last_actions, cells - 1)], last_actions)
        assert bool(jnp.array_equal(out.played_action, expected_act)), f"played_action mismatch g={g}"
        assert bool(jnp.array_equal(out.policy_tgt, jax.nn.one_hot(expected_act, cells + 1, dtype=jnp.float32)))
        assert bool(jnp.array_equal(out.beta_Q_target[jnp.arange(8), expected_act], bq[jnp.arange(8), last_actions]))


def test_stratified_eval_works_on_go9():
    env = make_env("go_9x9")

    def first_legal_player(state, key):
        del key
        action = jnp.argmax(state.legal_action_mask.astype(jnp.int32), axis=-1).astype(jnp.int32)
        return PlayerOutput(action=action, posterior=None)

    metrics = play_eval(
        env,
        first_legal_player,
        first_legal_player,
        jax.random.PRNGKey(5),
        batch_size=16,
        stratified_eval=True,
    )
    # Identical deterministic players with exact 8 Black / 8 White split must score exactly 50% with 0 draws.
    assert float(metrics.win_rate) == 0.5
    assert float(metrics.lose_rate) == 0.5
    assert float(metrics.draw_rate) == 0.0


def test_go9_kataconv_training_iteration_smoke():
    cfg_dir = str(Path(__file__).parents[1] / "scacchi" / "configs")
    with hydra.initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = hydra.compose(
            config_name="go9_kataconv",
            overrides=[
                "model.num_channels=32",
                "model.num_layers=2",
                "selfplay.batch_size=16",
                "selfplay.max_num_steps=2",
                "selfplay.search.binned_thompson.num_simulations=4",
                "selfplay.search.binned_thompson.max_depth=4",
                "selfplay.search.binned_thompson.search_kernel=xla",
                "training.batch_size=16",
                "training.symmetry_epochs=2",
                "eval.interval=0",
                "logging.wandb.enabled=false",
            ],
        )
    config = load_config(cfg)
    env = make_env(config.env.id, config.env.board_size)
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(0))
    opt = build_optimizer(model, config)
    step = make_training_iteration(env, config)
    metrics = step(model, opt, jax.random.PRNGKey(0))
    assert np.isfinite(float(metrics.policy_loss))
    assert np.isfinite(float(metrics.value_binned_loss))
    assert np.isfinite(float(metrics.q_binned_loss))


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="Go INT8 kernel requires CUDA")
def test_go9_katatf_int8_megakernel_matches_jax_bf16():
    from scacchi.native_binned.kata_tf import apply_kata_tf, pack_kata_tf, supports_kata_tf

    cfg_dir = str(Path(__file__).parents[1] / "scacchi" / "configs")
    with hydra.initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = hydra.compose(config_name="go9_katatf", overrides=["logging.wandb.enabled=false"])
    config = load_config(cfg)
    env = make_env(config.env.id, config.env.board_size)
    model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(3))
    assert supports_kata_tf(model)

    # Randomize zero-init head weights slightly so policy/q/pass heads are non-trivial!
    rng = jax.random.PRNGKey(99)
    pq = model.policy_q_head
    vh = model.value_head
    for i, leaf_owner in enumerate([pq.policy_conv, pq.q_conv, pq.pass_policy, pq.pass_q, vh.out]):
        leaf_owner.kernel[...] = (0.15 * jax.random.normal(jax.random.fold_in(rng, i), leaf_owner.kernel[...].shape)).astype(leaf_owner.kernel[...].dtype)

    # Play 25 random Go moves so midgame history planes + captures are populated.
    step_fn = jax.jit(jax.vmap(env.step))
    st = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.PRNGKey(1), 32))
    for s in range(25):
        logits = jnp.where(st.legal_action_mask, 0.0, -1e9)
        act = jax.random.categorical(jax.random.PRNGKey(200 + s), logits).astype(jnp.int32)
        st = step_fn(st, act)

    ref = model(st.observation, train=False)
    packed = pack_kata_tf(model, "int8")
    lg, vp, qp = apply_kata_tf(packed, st.observation, env.num_actions, config.model.bins.count)

    v_err = float(jnp.max(jnp.abs(vp - ref.value_probs)))
    q_err = float(jnp.max(jnp.abs(qp - ref.action_probs)))
    pass_q_err = float(jnp.max(jnp.abs(qp[:, -1] - ref.action_probs[:, -1])))
    assert v_err < 0.015, f"Go 9x9 KataTF INT8 value prob diff too large: {v_err}"
    assert q_err < 0.015, f"Go 9x9 KataTF INT8 Q prob diff too large: {q_err}"
    assert pass_q_err < 0.015, f"Go 9x9 KataTF INT8 pass-Q diff too large: {pass_q_err}"
