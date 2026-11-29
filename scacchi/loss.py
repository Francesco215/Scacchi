from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from flax import nnx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int
import optax

from .dirichlet_mctx.native_targets import (
    TARGET_BINNED,
    TARGET_PAD,
    TARGET_CATEGORICAL,
    TARGET_DIRICHLET,
    NativeTargetFields,
    native_fields_from_beta,
)
from .distributed import DISABLED_BATCH_PARALLEL, BatchParallel, assert_batch_axis_sharded
from .histogram import (
    CONCENTRATION_HISTOGRAM_BIN_EDGES,
    CONCENTRATION_HISTOGRAM_NUM_BINS,
    CONCENTRATION_HISTOGRAM_SERIES,
)
from . import binned

if TYPE_CHECKING:
    from .play import TrainingSamples


class Sample(NamedTuple):
    obs: Float[Array, "..."]
    policy_tgt: Float[Array, "*batch action"]
    value_tgt: Float[Array, "*batch"]
    played_action: Int[Array, "*batch"]
    policy_mask: Bool[Array, "*batch action"]
    value_mask: Bool[Array, "*batch"]
    beta_Q_target: Float[Array, "*batch action outcome"]
    beta_V_target: Float[Array, "*batch outcome"]
    q_supervised_pair_mask: Bool[Array, "*batch action"]
    q_pair_weight: Float[Array, "*batch action"]
    q_positive_evidence_action_mask: Bool[Array, "*batch action"] | None = None
    q_positive_policy_action_mask: Bool[Array, "*batch action"] | None = None
    policy_loss_mask: Bool[Array, "*batch"] | None = None
    value_loss_mask: Bool[Array, "*batch"] | None = None
    search_loss_mask: Bool[Array, "*batch"] | None = None
    outcome_mask: Bool[Array, "*batch"] | None = None
    q_target_kind: Int[Array, "*batch action"] | None = None
    q_target_weight: Float[Array, "*batch action"] | None = None
    q_target_outcome: Int[Array, "*batch action"] | None = None
    q_target_distance: Int[Array, "*batch action"] | None = None
    v_target_kind: Int[Array, "*batch"] | None = None
    v_target_weight: Float[Array, "*batch"] | None = None
    v_target_outcome: Int[Array, "*batch"] | None = None
    v_target_distance: Int[Array, "*batch"] | None = None


class TrainMetrics(NamedTuple):
    policy_loss: Float[Array, "*batch"]
    value_loss: Float[Array, "*batch"]
    policy_nll_loss: Float[Array, "*batch"]
    policy_kl_hat: Float[Array, "*batch"]
    policy_target_entropy: Float[Array, "*batch"]
    value_dir_kl_loss: Float[Array, "*batch"]
    q_dir_kl_loss: Float[Array, "*batch"]
    value_outcome_loss: Float[Array, "*batch"]
    q_outcome_loss: Float[Array, "*batch"]
    value_binned_loss: Float[Array, "*batch"]
    q_binned_loss: Float[Array, "*batch"]
    value_belief_entropy: Float[Array, "*batch"]
    value_belief_variance: Float[Array, "*batch"]
    q_belief_entropy: Float[Array, "*batch"]
    q_belief_variance: Float[Array, "*batch"]
    belief_head_is_binned: Float[Array, "*batch"]
    dirichlet_concentration_histogram_counts: Float[
        Array,
        "4 concentration_bin",
    ]
    alpha_V_concentration: Float[Array, "*batch"]
    alpha_Q_concentration: Float[Array, "*batch"]
    alpha_V_concentration_std: Float[Array, "*batch"]
    alpha_Q_concentration_std: Float[Array, "*batch"]
    alpha_V_dirichlet_concentration: Float[Array, "*batch"]
    alpha_Q_dirichlet_concentration: Float[Array, "*batch"]
    alpha_V_dirichlet_concentration_std: Float[Array, "*batch"]
    alpha_Q_dirichlet_concentration_std: Float[Array, "*batch"]
    alpha_V_categorical_concentration: Float[Array, "*batch"]
    alpha_Q_categorical_concentration: Float[Array, "*batch"]
    beta_V_concentration: Float[Array, "*batch"]
    beta_Q_concentration: Float[Array, "*batch"]
    beta_V_concentration_std: Float[Array, "*batch"]
    beta_Q_concentration_std: Float[Array, "*batch"]
    v_dirichlet_log_concentration_mae: Float[Array, "*batch"]
    q_dirichlet_log_concentration_mae: Float[Array, "*batch"]
    v_categorical_target_fraction: Float[Array, "*batch"]
    q_categorical_target_fraction: Float[Array, "*batch"]
    alpha_V_dirichlet_concentration_floor_fraction: Float[Array, "*batch"]
    alpha_Q_dirichlet_concentration_floor_fraction: Float[Array, "*batch"]
    alpha_V_dirichlet_concentration_clip_fraction: Float[Array, "*batch"]
    alpha_Q_dirichlet_concentration_clip_fraction: Float[Array, "*batch"]
    alpha_V_concentration_clip_fraction: Float[Array, "*batch"]
    alpha_Q_concentration_clip_fraction: Float[Array, "*batch"]
    alpha_V_categorical_concentration_reference_fraction: Float[
        Array,
        "*batch",
    ]
    alpha_Q_categorical_concentration_reference_fraction: Float[
        Array,
        "*batch",
    ]
    dirichlet_head_is_legacy: Float[Array, "*batch"]
    v_dirichlet_target_count: Float[Array, "*batch"]
    q_dirichlet_target_count: Float[Array, "*batch"]
    v_categorical_target_count: Float[Array, "*batch"]
    q_categorical_target_count: Float[Array, "*batch"]
    v_native_target_count: Float[Array, "*batch"]
    q_native_target_count: Float[Array, "*batch"]
    q_supervised_actions_per_row: Float[Array, "*batch"]
    q_positive_evidence_action_count: Float[Array, "*batch"]
    q_positive_policy_action_count: Float[Array, "*batch"]
    q_solved_action_count: Float[Array, "*batch"]
    q_supervised_action_count: Float[Array, "*batch"]
    q_supervised_action_fraction: Float[Array, "*batch"]
    data_value_mask_fraction: Float[Array, "*batch"]
    data_pass_fraction: Float[Array, "*batch"]
    data_terminations_per_row: Float[Array, "*batch"]
    data_psk_termination_fraction: Float[Array, "*batch"]


def _with_categorical_targets(
    targets: NativeTargetFields,
    head: Literal["q", "v"],
    mask: jax.Array,
    outcome: jax.Array,
) -> NativeTargetFields:
    """Replace selected V or Q targets with exact one-step outcomes."""

    updated = dict(targets)
    for field, value in (
        ("kind", TARGET_CATEGORICAL),
        ("weight", 1),
        ("outcome", outcome),
        ("distance", 1),
    ):
        name = f"{head}_target_{field}"
        previous = updated[name]
        updated[name] = jnp.where(mask, jnp.asarray(value, dtype=previous.dtype), previous)
    return cast(NativeTargetFields, updated)


def _empty_posterior_targets(
    policy_target: jax.Array,
    num_outcomes: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    q_pair_weight = policy_target * jnp.asarray(
        0.0,
        dtype=policy_target.dtype,
    )
    q_supervised_pair_mask = jnp.zeros_like(policy_target, dtype=jnp.bool_)
    beta_q = jnp.broadcast_to(
        q_pair_weight[..., None],
        policy_target.shape + (num_outcomes,),
    )
    beta_v_seed = jnp.sum(q_pair_weight, axis=-1, keepdims=True)
    beta_v = jnp.broadcast_to(
        beta_v_seed,
        policy_target.shape[:-1] + (num_outcomes,),
    )
    return beta_q, beta_v, q_supervised_pair_mask, q_pair_weight


def make_compute_input_for_lossfn(
    config,
    parallel: BatchParallel | None = None,
):
    parallel = DISABLED_BATCH_PARALLEL if parallel is None else parallel

    def compute_loss_input(source: TrainingSamples) -> Sample:
        source = assert_batch_axis_sharded(
            source,
            parallel,
            batch_axis=0,
            label="loss input data",
        )
        prediction = source.posterior.prediction
        metadata = source.posterior.metadata

        def metadata_value(field: str) -> Any | None:
            return None if metadata is None else getattr(metadata, field)

        policy = prediction.policy
        beta_q_target = prediction.alpha_q
        beta_v_target = prediction.alpha_v
        q_supervision = metadata_value("q_supervision")
        if (
            beta_q_target is None
            or beta_v_target is None
            or q_supervision is None
        ):
            (
                beta_q_target,
                beta_v_target,
                q_supervised_pair_mask,
                q_pair_weight,
            ) = _empty_posterior_targets(
                policy,
                config.env.resolved_num_outcomes(),
            )
        else:
            q_supervised_pair_mask = q_supervision.selected
            q_pair_weight = q_supervision.pair_weight
        q_positive_evidence_action_mask = metadata_value(
            "q_positive_evidence_action"
        )
        if q_positive_evidence_action_mask is None:
            q_positive_evidence_action_mask = jnp.zeros_like(
                policy,
                dtype=jnp.bool_,
            )
        q_positive_policy_action_mask = metadata_value(
            "q_positive_policy_action"
        )
        if q_positive_policy_action_mask is None:
            q_positive_policy_action_mask = jnp.zeros_like(
                policy,
                dtype=jnp.bool_,
            )

        def assert_native_targets(
            label: str,
            native_fields: NativeTargetFields,
        ) -> NativeTargetFields:
            return assert_batch_axis_sharded(native_fields, parallel, batch_axis=0, label=label)

        value_mask = jnp.cumsum(source.terminated[:, ::-1], axis=1)[:, ::-1] >= 1
        legal_policy_mask = jnp.any(source.legal_action_mask, axis=-1)
        policy_target_mask = jnp.sum(policy, axis=-1) > 0
        metadata_mask = metadata_value("mask")
        search_loss_mask = (
            metadata_mask
            if metadata_mask is not None
            else policy_target_mask
        )

        def trajectory_value_targets(
            reward: jax.Array,
            discount: jax.Array,
        ) -> jax.Array:
            def body_fn(carry: jax.Array, inputs) -> tuple[jax.Array, jax.Array]:
                step_reward, step_discount = inputs
                value = step_reward + step_discount * carry
                return value, value

            _, values = jax.lax.scan(
                body_fn,
                jnp.zeros((), dtype=reward.dtype),
                (reward[::-1], discount[::-1]),
            )
            return values[::-1]

        loss_mask_mode = config.training.losses.loss_mask_mode
        need_value_tgt = (
            not getattr(config.training, "last_step_diagnostics_only", False)
            or config.training.losses.policy_target_mode == "winner_action"
            or config.training.losses.value_outcome_weight != 0.0
            or config.training.losses.q_outcome_weight != 0.0
        )
        value_tgt = (
            jax.vmap(trajectory_value_targets)(source.reward, source.discount)
            if need_value_tgt
            else jnp.zeros_like(source.reward)
        )
        policy_tgt = jnp.asarray(policy)
        policy_loss_mask = legal_policy_mask & search_loss_mask
        value_loss_mask = search_loss_mask
        loss_mask_mode = config.training.losses.loss_mask_mode
        if loss_mask_mode == "value":
            policy_loss_mask = value_mask
            value_loss_mask = value_mask
        elif loss_mask_mode == "pgx":
            value_loss_mask = value_mask
        elif loss_mask_mode != "search":
            raise ValueError(f"unknown loss_mask_mode: {loss_mask_mode!r}")
        if config.training.losses.policy_target_mode == "winner_action":
            policy_tgt = jax.nn.one_hot(
                source.played_action,
                policy.shape[-1],
                dtype=policy.dtype,
            )
            policy_loss_mask = legal_policy_mask & value_mask & (value_tgt > 0)

        native_targets = _native_target_fields(metadata, beta_q_target, beta_v_target)
        native_targets = assert_native_targets("loss native_targets after defaults", native_targets)

        terminal_edge_targets = config.training.losses.terminal_edge_targets
        terminal_parent_targets = config.training.losses.terminal_parent_targets
        if terminal_edge_targets or terminal_parent_targets:
            outcome_index = _outcome_index(source.reward, config.env.resolved_num_outcomes())
            played_action_mask = jax.nn.one_hot(
                source.played_action,
                beta_q_target.shape[-2],
                dtype=bool,
            )
            terminal_action_mask = source.terminated[..., None] & played_action_mask

        if terminal_edge_targets:
            native_targets = _with_categorical_targets(
                native_targets, "q", terminal_action_mask, outcome_index[..., None],
            )
            q_supervised_pair_mask = (
                q_supervised_pair_mask | terminal_action_mask
            )
            if (
                config.training.losses.q_supervision.reduction
                == "legacy_normalized_source_weighted_mean"
            ):
                terminal_pair_weight = jnp.maximum(
                    q_pair_weight,
                    jnp.ones((), dtype=q_pair_weight.dtype),
                )
            else:
                terminal_pair_weight = jnp.ones(
                    (),
                    dtype=q_pair_weight.dtype,
                )
            q_pair_weight = jnp.where(
                terminal_action_mask,
                terminal_pair_weight,
                q_pair_weight,
            )
            native_targets = assert_native_targets(
                "loss native_targets after terminal_edge_targets",
                native_targets,
            )

        if terminal_parent_targets:
            terminal_win_mask = source.terminated & (source.reward > 0)
            policy_tgt = jnp.where(
                terminal_win_mask[..., None],
                played_action_mask.astype(policy_tgt.dtype),
                policy_tgt,
            )
            policy_loss_mask = policy_loss_mask | (terminal_win_mask & legal_policy_mask)
            value_loss_mask = value_loss_mask | terminal_win_mask
            native_targets = _with_categorical_targets(
                native_targets, "v", terminal_win_mask, outcome_index,
            )
            native_targets = assert_native_targets(
                "loss native_targets after terminal_parent_targets",
                native_targets,
            )

        if getattr(config.training, "lazy_minibatches", False):
            policy_tgt = policy_tgt.astype(jnp.bfloat16)
            beta_q_target = beta_q_target.astype(jnp.bfloat16)
            beta_v_target = beta_v_target.astype(jnp.bfloat16)
            q_pair_weight = q_pair_weight.astype(jnp.bfloat16)

        sample = Sample(
            obs=source.obs,
            policy_tgt=policy_tgt,
            value_tgt=value_tgt,
            played_action=source.played_action,
            policy_mask=source.legal_action_mask,
            value_mask=value_mask,
            beta_Q_target=beta_q_target,
            beta_V_target=beta_v_target,
            q_supervised_pair_mask=q_supervised_pair_mask,
            q_pair_weight=q_pair_weight,
            q_positive_evidence_action_mask=(
                q_positive_evidence_action_mask
            ),
            q_positive_policy_action_mask=q_positive_policy_action_mask,
            policy_loss_mask=policy_loss_mask,
            value_loss_mask=value_loss_mask,
            search_loss_mask=search_loss_mask,
            outcome_mask=value_mask,
            **native_targets,
        )
        return assert_batch_axis_sharded(sample, parallel, batch_axis=0, label="loss sample after native defaults")

    return compute_loss_input


def _masked_mean(loss: jax.Array, mask: jax.Array) -> jax.Array:
    mask_bool = mask.astype(jnp.bool_)
    mask_float = mask_bool.astype(loss.dtype)
    safe_loss = jnp.where(mask_bool, loss, jnp.zeros_like(loss))
    return jnp.sum(safe_loss) / jnp.maximum(jnp.sum(mask_float), 1)


def _masked_std(value: jax.Array, mask: jax.Array) -> jax.Array:
    """Population standard deviation over active finite-shape entries."""

    mean = _masked_mean(value, mask)
    variance = _masked_mean(jnp.square(value - mean), mask)
    return jnp.sqrt(jnp.maximum(variance, 0.0))


def _native_loss_mask(
    loss: jax.Array,
    mask: jax.Array,
    target_kind: jax.Array,
) -> jax.Array:
    """Keep every finite active native loss; no large-loss dead zone."""

    del target_kind
    return mask.astype(jnp.bool_) & jnp.isfinite(loss)


def _native_masked_mean(
    loss: jax.Array,
    mask: jax.Array,
    target_kind: jax.Array,
) -> jax.Array:
    active_mask = mask.astype(jnp.bool_)
    kept_mask = _native_loss_mask(loss, active_mask, target_kind)
    safe_loss = jnp.where(
        kept_mask,
        jnp.nan_to_num(loss),
        jnp.zeros_like(loss),
    )
    mean = _masked_mean(safe_loss, kept_mask)
    active_count = jnp.sum(active_mask.astype(loss.dtype))
    kept_count = jnp.sum(kept_mask.astype(loss.dtype))
    return jnp.where(
        (active_count > 0) & (kept_count == 0),
        jnp.asarray(jnp.nan, dtype=loss.dtype),
        mean,
    )


def _mask_or(mask: jax.Array | None, fallback: jax.Array) -> jax.Array:
    return fallback if mask is None else mask


def _native_target_fields(
    source: Any, beta_q: jax.Array, beta_v: jax.Array,
) -> NativeTargetFields:
    """Fill missing sidecars while leaving complete samples unchanged."""

    values = {field: getattr(source, field, None) for field in NativeTargetFields.__annotations__}
    if any(value is None for value in values.values()):
        values = {
            field: default if values[field] is None else values[field]
            for field, default in native_fields_from_beta(beta_q, beta_v).items()
        }
    return cast(NativeTargetFields, values)


def _zero_train_metrics_like(reference: jax.Array, **values: jax.Array) -> TrainMetrics:
    fields = {field: jnp.zeros_like(reference) for field in TrainMetrics._fields}
    fields["dirichlet_concentration_histogram_counts"] = jnp.zeros(
        (len(CONCENTRATION_HISTOGRAM_SERIES), CONCENTRATION_HISTOGRAM_NUM_BINS),
        dtype=reference.dtype,
    )
    fields.update(values)
    return TrainMetrics(**fields)


def concentration_histogram_bin_edges(
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Return the shared concentration histogram edges on a JAX device.

    `CONCENTRATION_HISTOGRAM_BIN_EDGES` is the host-friendly float tuple for
    constructing an equivalent pre-binned W&B histogram.
    """

    return jnp.asarray(CONCENTRATION_HISTOGRAM_BIN_EDGES, dtype=dtype)


def _masked_concentration_histogram_counts(
    concentration: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Count finite, selected concentrations on the shared fixed grid."""

    histogram_dtype = jnp.result_type(concentration.dtype, jnp.float32)
    concentration = concentration.astype(histogram_dtype)
    edges = concentration_histogram_bin_edges(histogram_dtype)
    valid = mask & jnp.isfinite(concentration)
    safe_concentration = jnp.where(valid, concentration, 0.0)
    # Searching only the internal edges makes the first and final bins catch
    # underflow and overflow respectively.  `side="right"` matches NumPy's
    # [left, right) convention at exact internal boundaries.
    bin_index = jnp.searchsorted(
        edges[1:-1],
        safe_concentration,
        side="right",
        # Identical binary-search comparisons, unrolled to avoid seven tiny
        # GPU loop iterations for each of the four diagnostic histograms.
        method="scan_unrolled",
    )
    return jnp.bincount(
        bin_index.reshape((-1,)),
        weights=valid.astype(histogram_dtype).reshape((-1,)),
        length=CONCENTRATION_HISTOGRAM_NUM_BINS,
    )


def _compute_losses(
    logits: jax.Array,
    value: jax.Array,
    data: Sample,
    config=None,
) -> tuple[jax.Array, jax.Array]:
    loss_mask_mode = (
        None if config is None else config.training.losses.loss_mask_mode
    )
    if loss_mask_mode == "pgx":
        # Exact replica of pgx examples/alphazero/train.py loss_fn: policy CE
        # over the full softmax (illegal actions included) on every frame;
        # value l2 multiplied by the completed-game mask, averaged over all
        # frames (not a masked mean).
        policy_loss = optax.softmax_cross_entropy(logits, data.policy_tgt)
        policy_loss = jnp.mean(policy_loss)
        value_loss = optax.l2_loss(value, data.value_tgt)
        value_loss = jnp.mean(value_loss * data.value_mask)
        return policy_loss, value_loss
    policy_loss_mask = _mask_or(data.policy_loss_mask, data.value_mask)
    value_loss_mask = _mask_or(data.value_loss_mask, data.value_mask)
    policy_loss = optax.softmax_cross_entropy(logits, data.policy_tgt, where=data.policy_mask)
    policy_loss = _masked_mean(policy_loss, policy_loss_mask)
    value_loss = optax.l2_loss(value, data.value_tgt)
    value_loss = _masked_mean(value_loss, value_loss_mask)
    return policy_loss, value_loss


def _categorical_entropy_from_probs(probs: jax.Array, mask: jax.Array) -> jax.Array:
    log_probs = jnp.log(jnp.clip(probs, jnp.finfo(probs.dtype).tiny, 1.0))
    entropy_terms = jnp.where(mask, probs * log_probs, 0.0)
    return -jnp.sum(entropy_terms, axis=-1)


def _outcome_index(value_tgt: jax.Array, num_outcomes: int) -> jax.Array:
    rounded = jnp.round(value_tgt).astype(jnp.int32)
    if num_outcomes == 2:
        return (rounded + 1) // 2
    if num_outcomes == 3:
        return rounded + 1
    raise ValueError(f"unsupported outcome count: {num_outcomes}")


def _gather_played_action(alpha_q: jax.Array, played_action: jax.Array) -> jax.Array:
    gather_ix = jnp.broadcast_to(
        played_action[..., None, None],
        (*played_action.shape, 1, alpha_q.shape[-1]),
    )
    return jnp.take_along_axis(alpha_q, gather_ix, axis=-2).squeeze(axis=-2)


def _gather_played_action_field(
    action_field: jax.Array,
    played_action: jax.Array,
) -> jax.Array:
    return jnp.take_along_axis(
        action_field,
        played_action[..., None],
        axis=-1,
    ).squeeze(axis=-1)


def _dirichlet_mean_categorical_nll(alpha: jax.Array, outcome: jax.Array) -> jax.Array:
    dtype = jnp.result_type(alpha, jnp.float32)
    eps = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    alpha = jnp.maximum(alpha.astype(dtype), eps)
    log_probs = jax.nn.log_softmax(jnp.log(alpha), axis=-1)
    clipped_outcome = jnp.clip(jnp.asarray(outcome, dtype=jnp.int32), 0, alpha.shape[-1] - 1)
    outcome_log_prob = jnp.take_along_axis(
        log_probs,
        clipped_outcome[..., None],
        axis=-1,
    ).squeeze(axis=-1)
    return -outcome_log_prob


def _dirichlet_mean_kl(beta: jax.Array, alpha: jax.Array) -> jax.Array:
    """Categorical KL between two Dirichlet means, independent of mass."""

    dtype = jnp.result_type(beta, alpha, jnp.float32)
    eps = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    beta = jnp.maximum(beta.astype(dtype), eps)
    alpha = jnp.maximum(alpha.astype(dtype), eps)
    target = jax.lax.stop_gradient(beta / jnp.sum(beta, axis=-1, keepdims=True))
    prediction_log = jax.nn.log_softmax(jnp.log(alpha), axis=-1)
    return jnp.sum(
        target
        * (
            jnp.log(jnp.maximum(target, eps))
            - prediction_log
        ),
        axis=-1,
    )


def _dirichlet_dispersion_loss(
    beta: jax.Array,
    alpha: jax.Array,
) -> jax.Array:
    """Coupled mean/inverse-concentration score for a Dirichlet target.

    For target concentration beta_0, prediction concentration c, and
    d=KL(mu(beta)||mu(alpha)), this evaluates

        expm1(log(c / beta_0)) - log(c / beta_0) + c * d.

    It is nonnegative and has its unique optimum at alpha == beta.
    """

    dtype = jnp.result_type(beta, alpha, jnp.float32)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    beta = jax.lax.stop_gradient(jnp.maximum(beta.astype(dtype), tiny))
    alpha = jnp.maximum(alpha.astype(dtype), tiny)
    beta_concentration = jnp.sum(beta, axis=-1)
    concentration = jnp.sum(alpha, axis=-1)
    target_mean = beta / beta_concentration[..., None]
    # Normalize through log-softmax so radial gradients remain finite even
    # when a direct log-concentration head predicts an extremely small mass.
    prediction_log_mean = jax.nn.log_softmax(jnp.log(alpha), axis=-1)
    mean_kl = jnp.sum(
        target_mean
        * (
            jnp.log(target_mean)
            - prediction_log_mean
        ),
        axis=-1,
    )
    log_ratio = jnp.log(concentration) - jnp.log(beta_concentration)
    return jnp.expm1(log_ratio) - log_ratio + concentration * mean_kl


def _categorical_dispersion_loss(
    alpha: jax.Array,
    outcome: jax.Array,
    reference_concentration: float,
) -> jax.Array:
    """Coupled exact-outcome/reference-concentration score."""

    reference_concentration = float(reference_concentration)
    if (
        not math.isfinite(reference_concentration)
        or reference_concentration <= 0.0
    ):
        raise ValueError(
            "categorical reference concentration must be finite and > 0; "
            f"got {reference_concentration}"
        )
    dtype = jnp.result_type(alpha, jnp.float32)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    alpha = jnp.maximum(alpha.astype(dtype), tiny)
    concentration = jnp.sum(alpha, axis=-1)
    prediction_log_mean = jax.nn.log_softmax(jnp.log(alpha), axis=-1)
    outcome = jnp.asarray(outcome, dtype=jnp.int32)
    valid_outcome = (outcome >= 0) & (outcome < alpha.shape[-1])
    safe_outcome = jnp.clip(outcome, 0, alpha.shape[-1] - 1)
    outcome_log_probability = jnp.take_along_axis(
        prediction_log_mean,
        safe_outcome[..., None],
        axis=-1,
    ).squeeze(axis=-1)
    mean_nll = -outcome_log_probability
    log_ratio = (
        jnp.log(concentration)
        - jnp.log(jnp.asarray(reference_concentration, dtype=dtype))
    )
    loss = jnp.expm1(log_ratio) - log_ratio + concentration * mean_nll
    return jnp.where(
        valid_outcome,
        loss,
        jnp.asarray(jnp.nan, dtype=loss.dtype),
    )


def _native_dirichlet_loss(
    beta: jax.Array,
    alpha: jax.Array,
    target_kind: jax.Array,
    target_outcome: jax.Array,
    target_weight: jax.Array,
    categorical_reference_concentration: float | None,
    loss_mode: str,
) -> jax.Array:
    target_kind = jnp.asarray(target_kind)
    target_outcome = jnp.asarray(target_outcome)
    target_weight = jnp.asarray(target_weight, dtype=alpha.dtype)
    dirichlet_target = target_kind == int(TARGET_DIRICHLET)
    categorical_target = target_kind == int(TARGET_CATEGORICAL)
    valid_categorical_outcome = (
        (target_outcome >= 0) & (target_outcome < alpha.shape[-1])
    )
    safe_beta = jnp.where(
        dirichlet_target[..., None],
        beta,
        jnp.ones_like(beta),
    )
    if loss_mode == "full":
        dir_loss = _dirichlet_dispersion_loss(safe_beta, alpha)
        reference_concentration = (
            1.0
            if categorical_reference_concentration is None
            else float(categorical_reference_concentration)
        )
        cat_loss = _categorical_dispersion_loss(
            alpha,
            jnp.where(valid_categorical_outcome, target_outcome, 0),
            reference_concentration,
        )
        if categorical_reference_concentration is None:
            cat_loss = jnp.where(
                categorical_target,
                jnp.asarray(jnp.nan, dtype=cat_loss.dtype),
                cat_loss,
            )
    elif loss_mode == "mean":
        dir_loss = _dirichlet_mean_kl(safe_beta, alpha)
        cat_loss = _dirichlet_mean_categorical_nll(
            alpha,
            jnp.where(valid_categorical_outcome, target_outcome, 0),
        )
    else:
        raise ValueError(f"unknown dirichlet_loss_mode: {loss_mode!r}")
    cat_loss = jnp.where(
        ~categorical_target | valid_categorical_outcome,
        cat_loss,
        jnp.asarray(jnp.nan, dtype=cat_loss.dtype),
    )
    loss = jnp.where(categorical_target, cat_loss, dir_loss)
    loss = jnp.where(target_kind == int(TARGET_PAD), 0.0, loss)
    loss = jnp.where(
        (target_kind == int(TARGET_DIRICHLET)) | (target_kind == int(TARGET_CATEGORICAL)),
        loss,
        0.0,
    )
    return target_weight * loss


def _weighted_loss_term(weight: float, loss: jax.Array) -> jax.Array:
    """Apply a configured loss weight without allowing ``0 * NaN``."""

    weight = float(weight)
    if weight == 0.0:
        return jnp.zeros_like(loss)
    return jnp.asarray(weight, dtype=loss.dtype) * loss


def _head_concentration_metrics(
    head: Literal["V", "Q"],
    alpha: jax.Array,
    beta: jax.Array,
    target_kind: jax.Array,
    mask: jax.Array,
    config,
    count_dtype: jnp.dtype,
) -> tuple[dict[str, jax.Array], tuple[jax.Array, jax.Array]]:
    """Compute the same concentration diagnostics for either V or Q."""

    mass = jnp.sum(alpha, axis=-1)
    target_mass = jnp.sum(beta, axis=-1)
    dirichlet = mask & (target_kind == int(TARGET_DIRICHLET))
    categorical = mask & (target_kind == int(TARGET_CATEGORICAL))
    native = mask & (target_kind != int(TARGET_PAD))
    tiny = jnp.asarray(jnp.finfo(count_dtype).tiny, dtype=count_dtype)
    log_error = jnp.abs(
        jnp.log(jnp.maximum(mass, tiny))
        - jnp.log(jnp.maximum(target_mass, tiny))
    )
    concentration = _masked_mean(mass, mask)
    zero = jnp.zeros_like(concentration)
    floor_fraction = clip_fraction = dirichlet_clip_fraction = reference_fraction = zero
    floor = config.model.dirichlet_concentration_floor
    clip = config.training.regularization.dirichlet_concentration_clip
    if floor is not None:
        threshold = jnp.asarray(float(floor) + max(1e-3, 0.01 * float(floor)), dtype=count_dtype)
        floor_fraction = _masked_mean((mass <= threshold).astype(mass.dtype), dirichlet)
    if clip is not None:
        threshold = jnp.asarray(float(clip) - 0.01 * float(clip), dtype=count_dtype)
        reference_fraction = _masked_mean((mass >= threshold).astype(mass.dtype), categorical)
        if str(config.model.dirichlet_head_parameterization) == "legacy":
            clip_range = float(clip) if floor is None else float(clip) - float(floor)
            threshold = jnp.asarray(float(clip) - 0.01 * clip_range, dtype=count_dtype)
            at_clip = (mass >= threshold).astype(mass.dtype)
            clip_fraction = _masked_mean(at_clip, mask)
            dirichlet_clip_fraction = _masked_mean(at_clip, dirichlet)

    lower = head.lower()
    metrics: dict[str, jax.Array] = {
        f"alpha_{head}_concentration": concentration,
        f"alpha_{head}_concentration_std": _masked_std(mass, mask),
        f"alpha_{head}_dirichlet_concentration": _masked_mean(mass, dirichlet),
        f"alpha_{head}_dirichlet_concentration_std": _masked_std(mass, dirichlet),
        f"alpha_{head}_categorical_concentration": _masked_mean(mass, categorical),
        f"beta_{head}_concentration": _masked_mean(target_mass, dirichlet),
        f"beta_{head}_concentration_std": _masked_std(target_mass, dirichlet),
        f"{lower}_dirichlet_log_concentration_mae": _masked_mean(log_error, dirichlet),
        f"{lower}_categorical_target_fraction": _masked_mean(categorical.astype(alpha.dtype), native),
        f"{lower}_dirichlet_target_count": jnp.sum(dirichlet.astype(count_dtype)),
        f"{lower}_categorical_target_count": jnp.sum(categorical.astype(count_dtype)),
        f"{lower}_native_target_count": jnp.sum(native.astype(count_dtype)),
        f"alpha_{head}_dirichlet_concentration_floor_fraction": floor_fraction,
        f"alpha_{head}_dirichlet_concentration_clip_fraction": dirichlet_clip_fraction,
        f"alpha_{head}_concentration_clip_fraction": clip_fraction,
        f"alpha_{head}_categorical_concentration_reference_fraction": reference_fraction,
    }
    # Compare prior and posterior on the same finite population.
    histogram_mask = dirichlet & jnp.isfinite(mass) & jnp.isfinite(target_mass)
    histograms = (
        _masked_concentration_histogram_counts(mass, histogram_mask),
        _masked_concentration_histogram_counts(target_mass, histogram_mask),
    )
    return metrics, histograms


def _native_binned_loss(target, probs, kind, outcome, weight):
    """NLL of the search's belief under the predicted one, per head entry.

    A proven outcome is a point mass on the first (loss) or last (win) atom.
    """
    kind = jnp.asarray(kind)
    valid = (kind == TARGET_BINNED) | (kind == TARGET_CATEGORICAL)
    index = jnp.asarray(outcome, dtype=jnp.int32) * (probs.shape[-1] - 1)
    exact = jax.nn.one_hot(index, probs.shape[-1], dtype=probs.dtype)
    target = jnp.where((kind == TARGET_CATEGORICAL)[..., None], exact, target)
    target = jax.lax.stop_gradient(jnp.where(valid[..., None], target, 0.0))
    loss = -jnp.sum(target * jnp.log(jnp.maximum(probs, jnp.finfo(probs.dtype).tiny)), axis=-1)
    return loss * jnp.where(valid, weight, 0.0)


def _compute_dirichlet_losses(
    logits: jax.Array,
    alpha_v: jax.Array,
    alpha_q: jax.Array,
    data: Sample,
    config,
    *,
    bin_support: jax.Array | None = None,
) -> tuple[jax.Array, TrainMetrics]:
    """Shared V/Q masking and reductions for Dirichlet or binned beliefs."""
    native_fields = _native_target_fields(data, data.beta_Q_target, data.beta_V_target)
    policy_loss_mask = _mask_or(data.policy_loss_mask, data.value_mask)
    value_loss_mask = _mask_or(data.value_loss_mask, data.value_mask)
    search_loss_mask = _mask_or(data.search_loss_mask, policy_loss_mask)
    policy_tgt_f32 = data.policy_tgt.astype(logits.dtype)
    beta_v_f32 = data.beta_V_target.astype(alpha_v.dtype)
    beta_q_f32 = data.beta_Q_target.astype(alpha_q.dtype)
    policy_loss = optax.softmax_cross_entropy(logits, policy_tgt_f32, where=data.policy_mask)
    policy_loss = _masked_mean(policy_loss, policy_loss_mask)
    policy_target_entropy = _categorical_entropy_from_probs(policy_tgt_f32, data.policy_mask)
    policy_target_entropy = _masked_mean(policy_target_entropy, policy_loss_mask)
    policy_kl_hat = jax.lax.stop_gradient(policy_loss - policy_target_entropy)

    categorical_reference_concentration = (
        config.training.regularization.dirichlet_concentration_clip
    )
    dirichlet_loss_mode = str(config.training.losses.dirichlet_loss_mode)
    def native_loss(beta, alpha, kind, outcome, weight):
        if bin_support is not None:
            return _native_binned_loss(beta, alpha, kind, outcome, weight)
        return _native_dirichlet_loss(beta, alpha, kind, outcome, weight, categorical_reference_concentration, dirichlet_loss_mode)

    value_dir_kl = native_loss(
        beta_v_f32,
        alpha_v,
        native_fields["v_target_kind"],
        native_fields["v_target_outcome"],
        native_fields["v_target_weight"],
    )
    value_dir_kl_loss = _native_masked_mean(
        value_dir_kl,
        value_loss_mask,
        native_fields["v_target_kind"],
    )

    q_dir_kl = native_loss(
        beta_q_f32,
        alpha_q,
        native_fields["q_target_kind"],
        native_fields["q_target_outcome"],
        native_fields["q_target_weight"],
    )
    q_row_mask = (
        value_loss_mask
        if config.training.losses.loss_mask_mode == "value"
        else search_loss_mask
    )
    q_supervised_pair_mask = (
        data.q_supervised_pair_mask
        & data.policy_mask
        & q_row_mask[..., None]
    )
    q_pair_weights = jnp.where(
        q_supervised_pair_mask,
        data.q_pair_weight,
        0.0,
    )
    q_dir_kl_mask = _native_loss_mask(
        q_dir_kl,
        q_supervised_pair_mask,
        native_fields["q_target_kind"],
    )
    q_pair_reduction = config.training.losses.q_supervision.reduction
    if q_pair_reduction == "mean_over_selected_state_action_pairs":
        q_dir_kl_loss = _native_masked_mean(
            q_dir_kl,
            q_supervised_pair_mask,
            native_fields["q_target_kind"],
        )
    elif q_pair_reduction == "legacy_normalized_source_weighted_mean":
        q_pair_weights = jnp.where(
            q_dir_kl_mask,
            q_pair_weights,
            0.0,
        )
        q_dir_kl = jnp.where(
            q_dir_kl_mask,
            jnp.nan_to_num(q_dir_kl),
            jnp.zeros_like(q_dir_kl),
        )
        q_eps = jnp.asarray(jnp.finfo(q_dir_kl.dtype).eps, dtype=q_dir_kl.dtype)
        q_dir_kl_loss = jnp.sum(q_pair_weights * q_dir_kl) / jnp.maximum(
            jnp.sum(q_pair_weights),
            q_eps,
        )
        q_dir_kl_loss = jnp.where(
            jnp.any(q_supervised_pair_mask) & ~jnp.any(q_dir_kl_mask),
            jnp.asarray(jnp.nan, dtype=q_dir_kl_loss.dtype),
            q_dir_kl_loss,
        )
    else:
        raise ValueError(f"unknown Q pair reduction: {q_pair_reduction!r}")

    outcome_mask = _mask_or(data.outcome_mask, data.value_mask)
    outcome_index = _outcome_index(data.value_tgt, config.env.resolved_num_outcomes())
    def outcome_nll(alpha):
        if bin_support is not None:
            p = binned.mean(alpha, bin_support)
            alpha = jnp.stack((1.0 - p, p), axis=-1)
        return _dirichlet_mean_categorical_nll(alpha, outcome_index)
    value_outcome = outcome_nll(alpha_v)
    value_outcome_mask = outcome_mask & (
        native_fields["v_target_kind"] != int(TARGET_CATEGORICAL)
    )
    value_outcome_loss = _masked_mean(value_outcome, value_outcome_mask)
    played_alpha_q = _gather_played_action(alpha_q, data.played_action)
    q_outcome = outcome_nll(played_alpha_q)
    played_q_target_kind = _gather_played_action_field(
        native_fields["q_target_kind"],
        data.played_action,
    )
    q_outcome_mask = outcome_mask & (
        played_q_target_kind != int(TARGET_CATEGORICAL)
    )
    q_outcome_loss = _masked_mean(q_outcome, q_outcome_mask)

    count_dtype = alpha_v.dtype
    concentration_metrics = {}
    histograms = []
    belief_metrics = {}
    for head, alpha, beta, kind, mask in (
        ("V", alpha_v, beta_v_f32, native_fields["v_target_kind"], value_loss_mask),
        ("Q", alpha_q, beta_q_f32, native_fields["q_target_kind"], q_supervised_pair_mask),
    ):
        if bin_support is not None:
            entropy = -jnp.sum(alpha * jnp.log(jnp.maximum(alpha, jnp.finfo(alpha.dtype).tiny)), axis=-1)
            mu = binned.mean(alpha, bin_support)
            variance = jnp.sum(alpha * (bin_support - mu[..., None]) ** 2, axis=-1)
            prefix = "value" if head == "V" else "q"
            belief_metrics[f"{prefix}_belief_entropy"] = _masked_mean(entropy, mask)
            belief_metrics[f"{prefix}_belief_variance"] = _masked_mean(variance, mask)
            lower = head.lower()
            categorical_count = jnp.sum((mask & (kind == TARGET_CATEGORICAL)).astype(count_dtype))
            native_count = jnp.sum((mask & (kind != TARGET_PAD)).astype(count_dtype))
            belief_metrics[f"{lower}_categorical_target_count"] = categorical_count
            belief_metrics[f"{lower}_native_target_count"] = native_count
            belief_metrics[f"{lower}_categorical_target_fraction"] = categorical_count / jnp.maximum(native_count, 1)
            continue
        head_metrics, head_histograms = _head_concentration_metrics(
            head, alpha, beta, kind, mask, config, count_dtype,
        )
        concentration_metrics.update(head_metrics)
        histograms.extend(head_histograms)

    q_supervised_actions_per_row = _masked_mean(
        jnp.sum(q_supervised_pair_mask.astype(count_dtype), axis=-1),
        q_row_mask,
    )
    q_population_mask = data.policy_mask & q_row_mask[..., None]
    q_positive_evidence_action_mask = (
        _mask_or(
            data.q_positive_evidence_action_mask,
            jnp.zeros_like(q_population_mask),
        )
        & q_population_mask
    )
    q_positive_policy_action_mask = (
        _mask_or(
            data.q_positive_policy_action_mask,
            jnp.zeros_like(q_population_mask),
        )
        & q_population_mask
    )
    q_solved_action_mask = q_population_mask & (
        native_fields["q_target_kind"] == int(TARGET_CATEGORICAL)
    )
    q_positive_evidence_action_count = jnp.sum(
        q_positive_evidence_action_mask.astype(count_dtype)
    )
    q_positive_policy_action_count = jnp.sum(
        q_positive_policy_action_mask.astype(count_dtype)
    )
    q_solved_action_count = jnp.sum(
        q_solved_action_mask.astype(count_dtype)
    )
    q_supervised_action_count = jnp.sum(
        q_supervised_pair_mask.astype(count_dtype)
    )
    q_population_action_count = jnp.sum(
        q_population_mask.astype(count_dtype)
    )
    q_supervised_action_fraction = q_supervised_action_count / jnp.maximum(
        q_population_action_count,
        jnp.ones((), dtype=count_dtype),
    )

    total_loss = sum(
        (
            _weighted_loss_term(config.training.losses.policy_weight, policy_loss),
            _weighted_loss_term(
                config.training.losses.value_dir_kl_weight,
                value_dir_kl_loss,
            ),
            _weighted_loss_term(
                config.training.losses.q_dir_kl_weight,
                q_dir_kl_loss,
            ),
            _weighted_loss_term(
                config.training.losses.value_outcome_weight,
                value_outcome_loss,
            ),
            _weighted_loss_term(
                config.training.losses.q_outcome_weight,
                q_outcome_loss,
            ),
        ),
        start=jnp.zeros_like(policy_loss),
    )
    metrics = _zero_train_metrics_like(
        policy_loss,
        policy_loss=policy_loss,
        value_loss=value_dir_kl_loss,
        policy_nll_loss=policy_loss,
        policy_kl_hat=policy_kl_hat,
        policy_target_entropy=policy_target_entropy,
        value_dir_kl_loss=value_dir_kl_loss if bin_support is None else jnp.zeros_like(value_dir_kl_loss),
        q_dir_kl_loss=q_dir_kl_loss if bin_support is None else jnp.zeros_like(q_dir_kl_loss),
        value_binned_loss=value_dir_kl_loss if bin_support is not None else jnp.zeros_like(value_dir_kl_loss),
        q_binned_loss=q_dir_kl_loss if bin_support is not None else jnp.zeros_like(q_dir_kl_loss),
        belief_head_is_binned=jnp.asarray(bin_support is not None, dtype=count_dtype),
        value_outcome_loss=value_outcome_loss,
        q_outcome_loss=q_outcome_loss,
        dirichlet_concentration_histogram_counts=jnp.stack(histograms, axis=0) if histograms else jnp.zeros((len(CONCENTRATION_HISTOGRAM_SERIES), CONCENTRATION_HISTOGRAM_NUM_BINS), dtype=count_dtype),
        dirichlet_head_is_legacy=jnp.asarray(
            str(config.model.dirichlet_head_parameterization) == "legacy",
            dtype=count_dtype,
        ),
        **concentration_metrics,
        **belief_metrics,
        q_supervised_actions_per_row=q_supervised_actions_per_row,
        q_positive_evidence_action_count=q_positive_evidence_action_count,
        q_positive_policy_action_count=q_positive_policy_action_count,
        q_solved_action_count=q_solved_action_count,
        q_supervised_action_count=q_supervised_action_count,
        q_supervised_action_fraction=q_supervised_action_fraction,
    )
    return total_loss, metrics


def _training_output(model, optimizer, observations, config):
    if getattr(model, "training_kernel", "xla") in {"int8", "int8_fused", "int8_fused_core", "nvfp4", "mxfp8", "nvfp4_ffn_l3"}:
        # The optimizer step is checkpointed; a resumed run continues its rounding stream.
        key = jax.random.fold_in(jax.random.key(config.run.seed), optimizer.step[...])
        return model(observations, train=True, training_key=key)
    return model(observations, train=True)


def train(model: Any, optimizer: nnx.Optimizer, data: Sample, config):
    def loss_fn(model: Any):
        output = _training_output(model, optimizer, data.obs, config)
        if isinstance(output, binned.BinnedOutput):
            return _compute_dirichlet_losses(output.logits, output.value_probs, output.action_probs, data, config, bin_support=output.support)
        if len(output) == 2:
            logits, value = output
            policy_loss, value_loss = _compute_losses(logits, value, data, config)
            metrics = _zero_train_metrics_like(
                policy_loss,
                policy_loss=policy_loss,
                value_loss=value_loss,
                policy_nll_loss=policy_loss,
            )
            return policy_loss + value_loss, metrics

        logits, alpha_v, alpha_q = output
        return _compute_dirichlet_losses(logits, alpha_v, alpha_q, data, config)

    (_, metrics), grads = nnx.value_and_grad(
        loss_fn,
        has_aux=True,
    )(model)
    optimizer.update(model, grads)
    return metrics


def train_binned_fast(
    model: Any,
    optimizer: nnx.Optimizer,
    data: Sample,
    config,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lightweight gradient step for AZBinnedNet without per-step diagnostic reductions."""

    def loss_fn(model: Any):
        output = _training_output(model, optimizer, data.obs, config)
        logits, alpha_v, alpha_q = output.logits, output.value_probs, output.action_probs
        policy_loss_mask = _mask_or(data.policy_loss_mask, data.value_mask)
        value_loss_mask = _mask_or(data.value_loss_mask, data.value_mask)
        search_loss_mask = _mask_or(data.search_loss_mask, policy_loss_mask)

        policy_loss = optax.softmax_cross_entropy(
            logits, data.policy_tgt.astype(logits.dtype), where=data.policy_mask
        )
        policy_loss = _masked_mean(policy_loss, policy_loss_mask)

        v_kind = data.v_target_kind
        v_loss = _native_binned_loss(
            data.beta_V_target.astype(alpha_v.dtype),
            alpha_v,
            v_kind,
            data.v_target_outcome,
            data.v_target_weight,
        )
        v_loss = _native_masked_mean(v_loss, value_loss_mask, v_kind)

        q_kind = data.q_target_kind
        q_loss_raw = _native_binned_loss(
            data.beta_Q_target.astype(alpha_q.dtype),
            alpha_q,
            q_kind,
            data.q_target_outcome,
            data.q_target_weight,
        )
        q_row_mask = value_loss_mask if config.training.losses.loss_mask_mode == "value" else search_loss_mask
        q_pair_mask = data.q_supervised_pair_mask & data.policy_mask & q_row_mask[..., None]
        if config.training.losses.q_supervision.reduction == "mean_over_selected_state_action_pairs":
            q_loss = _native_masked_mean(q_loss_raw, q_pair_mask, q_kind)
        else:
            q_dir_kl_mask = _native_loss_mask(q_loss_raw, q_pair_mask, q_kind)
            weights = jnp.where(q_dir_kl_mask, data.q_pair_weight.astype(q_loss_raw.dtype), 0.0)
            safe_q = jnp.where(q_dir_kl_mask, jnp.nan_to_num(q_loss_raw), 0.0)
            q_loss = jnp.sum(weights * safe_q) / jnp.maximum(jnp.sum(weights), jnp.finfo(q_loss_raw.dtype).eps)

        total = (
            _weighted_loss_term(config.training.losses.policy_weight, policy_loss)
            + _weighted_loss_term(config.training.losses.value_dir_kl_weight, v_loss)
            + _weighted_loss_term(config.training.losses.q_dir_kl_weight, q_loss)
        )
        return total, (policy_loss, v_loss, q_loss)

    (_, losses), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return losses
