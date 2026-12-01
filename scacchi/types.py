from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import math
from typing import Any, cast
import warnings

from omegaconf import DictConfig, OmegaConf


class Network(StrEnum):
    aznet = "aznet"
    aznet_dirichlet = "aznet_dirichlet"
    aznet_binned = "aznet_binned"
    aznet_kata_conv = "aznet_kata_conv"
    aznet_kata_transformer = "aznet_kata_transformer"
    aznet_inkling = "aznet_inkling"
    boardlaw = "boardlaw"
    boardlaw_dirichlet = "boardlaw_dirichlet"


class RezeroKernelInit(StrEnum):
    variance_scaling = "variance_scaling"
    orthogonal = "orthogonal"


class ActionCommitmentType(StrEnum):
    posterior_argmax = "posterior_argmax"
    posterior_sample = "posterior_sample"
    search_action = "search_action"


class SearchKind(StrEnum):
    policy = "policy"
    gumbel = "gumbel"
    dirichlet_thompson = "dirichlet_thompson"
    binned_thompson = "binned_thompson"


class PosteriorUpdateKind(StrEnum):
    monte_carlo = "monte_carlo"
    numerical = "numerical"


class RootPolicySupport(StrEnum):
    all_legal = "all_legal"
    search_evidence = "search_evidence"


class QActionSet(StrEnum):
    positive_search_evidence_or_solved = (
        "positive_search_evidence_or_solved"
    )
    positive_posterior_policy_or_solved = (
        "positive_posterior_policy_or_solved"
    )


class QPairReduction(StrEnum):
    mean_over_selected_state_action_pairs = (
        "mean_over_selected_state_action_pairs"
    )
    # Deprecated: retained only so migrated historical configurations and
    # checkpoint metadata reproduce their original normalized weighting.
    legacy_normalized_source_weighted_mean = (
        "legacy_normalized_source_weighted_mean"
    )


class DirichletLossMode(StrEnum):
    full = "full"
    mean = "mean"


class DirichletHeadParameterization(StrEnum):
    log_concentration = "log_concentration"
    # Checkpoint-compatibility path for heads trained before the direct
    # log-concentration parameterization was introduced.
    legacy = "legacy"


class KataTransformerTrainingKernel(StrEnum):
    xla = "xla"
    fused_bf16 = "fused_bf16"
    persistent_bf16 = "persistent_bf16"
    int8 = "int8"
    int8_switchback = "int8_switchback"
    mxfp8 = "mxfp8"
    int8_fused = "int8_fused"
    int8_fused_core = "int8_fused_core"


class LossMaskMode(StrEnum):
    search = "search"
    value = "value"
    # Replicate pgx examples/alphazero/train.py exactly: policy CE unmasked
    # (softmax over all actions, all frames), value loss mean(l2 * value_mask).
    pgx = "pgx"


class PolicyTargetMode(StrEnum):
    search = "search"
    winner_action = "winner_action"


class EvalBaseline(StrEnum):
    checkpoint = "checkpoint"
    pgx = "pgx"
    none = "none"
    random = "random"


def _require_ge(name: str, value: int | None, minimum: int) -> None:
    if value is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value}.")


def _require_gt(name: str, value: float | int | None, minimum: float) -> None:
    if value is not None and (
        not math.isfinite(float(value)) or value <= minimum
    ):
        raise ValueError(f"{name} must be > {minimum}; got {value}.")


@dataclass
class RunConfig:
    seed: int = 0
    max_num_iters: int = 400


@dataclass
class EnvConfig:
    id: str = "go_9x9"
    board_size: int | None = None
    num_outcomes: int | None = None

    def resolved_num_outcomes(self) -> int:
        if self.num_outcomes is not None:
            return int(self.num_outcomes)
        return 2 if self.id == "hex" else 3


@dataclass
class BinConfig:
    """Evenly spaced atoms on [0, 1] that carry a belief over win probability."""

    # Odd, so that 0, 0.5 and 1 are all atoms.
    count: int = 9

    def __post_init__(self) -> None:
        if self.count < 3 or self.count % 2 != 1:
            raise ValueError("bins.count must be odd and >= 3")


@dataclass
class DirichletHeadConfig:
    """How a Dirichlet value or Q head turns its outputs into concentrations."""

    parameterization: DirichletHeadParameterization = DirichletHeadParameterization.log_concentration
    # Used only by the legacy checkpoint-compatible parameterization.
    concentration_floor: float | None = None
    initial_concentration: float | None = None

    def __post_init__(self) -> None:
        _require_gt("dirichlet_head.concentration_floor", self.concentration_floor, 0.0)
        _require_gt("dirichlet_head.initial_concentration", self.initial_concentration, 0.0)
        if self.parameterization == DirichletHeadParameterization.log_concentration and self.concentration_floor is not None:
            raise ValueError("dirichlet_head.concentration_floor is incompatible with the direct log-concentration head; remove the floor or set dirichlet_head.parameterization='legacy' when loading an old checkpoint.")


# One config type per network class. It holds every option of that architecture and nothing else, and it is the
# first argument of the class's constructor. ModelConfig.network selects which one is built.
@dataclass
class AZNetConfig:
    """AZNet: AlphaZero ResNet with a policy head and a scalar value head."""

    channels: int = 128
    blocks: int = 6
    resnet_v2: bool = True
    compute_dtype: str = "float32"


@dataclass
class AZDirichletNetConfig:
    """AZDirichletNet: the AlphaZero ResNet with Dirichlet value and Q heads."""

    channels: int = 128
    blocks: int = 6
    resnet_v2: bool = True
    compute_dtype: str = "float32"
    fp8_training: bool = False
    dirichlet_head: DirichletHeadConfig = field(default_factory=DirichletHeadConfig)


@dataclass
class AZBinnedNetConfig:
    """AZBinnedNet: the AlphaZero ResNet with binned value and Q beliefs."""

    channels: int = 128
    blocks: int = 6
    resnet_v2: bool = True
    compute_dtype: str = "float32"
    fp8_training: bool = False
    bins: BinConfig = field(default_factory=BinConfig)


@dataclass
class KataConvConfig:
    """AZKataConvBinnedNet: KataGo-style ConvNet with binned beliefs."""

    channels: int = 128
    blocks: int = 6
    compute_dtype: str = "bfloat16"
    fp8_training: bool = False
    canonicalize_hex_color: bool = True
    bins: BinConfig = field(default_factory=BinConfig)


@dataclass
class KataTransformerConfig:
    """AZKataTransformerBinnedNet: KataGo-style transformer with binned beliefs."""

    channels: int = 192
    blocks: int = 4
    # None derives the width from channels and inner_blocks.
    mid_channels: int | None = None
    ffn_channels: int | None = None
    heads: int = 6
    inner_blocks: int = 1
    qk_norm: bool = True
    infer_chunk_size: int = 512
    training_kernel: KataTransformerTrainingKernel = KataTransformerTrainingKernel.xla
    compute_dtype: str = "bfloat16"
    fp8_training: bool = False
    canonicalize_hex_color: bool = True
    bins: BinConfig = field(default_factory=BinConfig)

    def __post_init__(self) -> None:
        self.training_kernel = KataTransformerTrainingKernel(self.training_kernel)


@dataclass
class InklingConfig:
    """AZInklingBinnedNet: dense Inkling trunk with binned beliefs."""

    channels: int = 192
    blocks: int = 6
    layers_per_block: int = 2
    passes: int = 1
    # None is twice the channel count.
    ffn_channels: int | None = None
    heads: int = 6
    kv_heads: int = 2
    gate_rank: int = 32
    infer_chunk_size: int = 512
    compute_dtype: str = "bfloat16"
    fp8_training: bool = False
    canonicalize_hex_color: bool = True
    bins: BinConfig = field(default_factory=BinConfig)


@dataclass
class BoardlawConfig:
    """BoardlawNet: fully connected ReZero net with a policy head and a scalar value head."""

    channels: int = 128
    blocks: int = 6
    compute_dtype: str = "float32"
    rezero_kernel_init: RezeroKernelInit = RezeroKernelInit.variance_scaling


@dataclass
class BoardlawDirichletConfig:
    """BoardlawDirichletNet: the fully connected ReZero net with Dirichlet value and Q heads."""

    channels: int = 128
    blocks: int = 6
    compute_dtype: str = "float32"
    rezero_kernel_init: RezeroKernelInit = RezeroKernelInit.variance_scaling
    legacy_dirichlet_head_init: bool = False
    dirichlet_head: DirichletHeadConfig = field(default_factory=DirichletHeadConfig)


NetworkConfig = AZNetConfig | AZDirichletNetConfig | AZBinnedNetConfig | KataConvConfig | KataTransformerConfig | InklingConfig | BoardlawConfig | BoardlawDirichletConfig


@dataclass
class ModelConfig:
    """`network` selects exactly one of the blocks below; each block is named after the network it configures."""

    network: Network = Network.aznet
    aznet: AZNetConfig = field(default_factory=AZNetConfig)
    aznet_dirichlet: AZDirichletNetConfig = field(default_factory=AZDirichletNetConfig)
    aznet_binned: AZBinnedNetConfig = field(default_factory=AZBinnedNetConfig)
    aznet_kata_conv: KataConvConfig = field(default_factory=KataConvConfig)
    aznet_kata_transformer: KataTransformerConfig = field(default_factory=KataTransformerConfig)
    aznet_inkling: InklingConfig = field(default_factory=InklingConfig)
    boardlaw: BoardlawConfig = field(default_factory=BoardlawConfig)
    boardlaw_dirichlet: BoardlawDirichletConfig = field(default_factory=BoardlawDirichletConfig)

    def active(self) -> NetworkConfig:
        return cast(NetworkConfig, getattr(self, str(self.network)))

    def dirichlet_head(self) -> DirichletHeadConfig | None:
        """The Dirichlet head of the selected network, or None when its beliefs are not Dirichlet."""
        if self.network == Network.aznet_dirichlet:
            return self.aznet_dirichlet.dirichlet_head
        if self.network == Network.boardlaw_dirichlet:
            return self.boardlaw_dirichlet.dirichlet_head
        return None


@dataclass
class PolicySearchConfig:
    temperature: float = 1.0

    def __post_init__(self) -> None:
        _require_gt("search.policy.temperature", self.temperature, 0.0)


@dataclass
class GumbelSearchConfig:
    num_simulations: int = 32
    gumbel_scale: float = 1.0

    def __post_init__(self) -> None:
        _require_ge("search.gumbel.num_simulations", self.num_simulations, 1)
        _require_gt("search.gumbel.gumbel_scale", self.gumbel_scale, 0.0)


@dataclass
class MonteCarloPosteriorUpdateConfig:
    # Prior mass in gamma = n / (kappa + n) for bottom-up cache repair.
    kappa: float = 4.0
    # Shared Monte Carlo budget for internal repair and the root readout.
    policy_samples: int = 32
    policy_sample_chunk_size: int | None = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.kappa):
            raise ValueError(
                "search.dirichlet_thompson.posterior_update.monte_carlo.kappa "
                f"must be finite; got {self.kappa}."
            )
        _require_gt(
            "search.dirichlet_thompson.posterior_update.monte_carlo.kappa",
            self.kappa,
            0.0,
        )
        _require_ge(
            "search.dirichlet_thompson.posterior_update.monte_carlo."
            "policy_samples",
            self.policy_samples,
            1,
        )
        _require_ge(
            "search.dirichlet_thompson.posterior_update.monte_carlo."
            "policy_sample_chunk_size",
            self.policy_sample_chunk_size,
            1,
        )


@dataclass
class NumericalPosteriorUpdateConfig:
    # Prior mass in gamma = n / (kappa + n) for bottom-up cache repair.
    kappa: float = 4.0
    half_width: int = 10
    tail_scale: float = 8.0
    min_half_range: float = 6.0
    max_half_range: float = 11.0
    # An unsafe quadrature estimate falls back to winner Monte Carlo.
    fallback_policy_samples: int = 32
    fallback_policy_sample_chunk_size: int | None = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.kappa):
            raise ValueError(
                "search.dirichlet_thompson.posterior_update.numerical.kappa "
                f"must be finite; got {self.kappa}."
            )
        _require_gt(
            "search.dirichlet_thompson.posterior_update.numerical.kappa",
            self.kappa,
            0.0,
        )
        _require_ge(
            "search.dirichlet_thompson.posterior_update.numerical."
            "fallback_policy_samples",
            self.fallback_policy_samples,
            1,
        )
        _require_ge(
            "search.dirichlet_thompson.posterior_update.numerical."
            "fallback_policy_sample_chunk_size",
            self.fallback_policy_sample_chunk_size,
            1,
        )
        _require_ge(
            "search.dirichlet_thompson.posterior_update.numerical.half_width",
            self.half_width,
            1,
        )
        for name, value in (
            (
                "search.dirichlet_thompson.posterior_update.numerical."
                "tail_scale",
                self.tail_scale,
            ),
            (
                "search.dirichlet_thompson.posterior_update.numerical."
                "min_half_range",
                self.min_half_range,
            ),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0; got {value}.")
        if (
            not math.isfinite(self.max_half_range)
            or self.max_half_range < self.min_half_range
        ):
            raise ValueError(
                "search.dirichlet_thompson.posterior_update.numerical."
                "max_half_range must be finite and >= min_half_range; got "
                f"{self.max_half_range} and {self.min_half_range}."
            )


@dataclass
class PosteriorUpdateConfig:
    kind: PosteriorUpdateKind = PosteriorUpdateKind.monte_carlo
    monte_carlo: MonteCarloPosteriorUpdateConfig = field(
        default_factory=MonteCarloPosteriorUpdateConfig
    )
    numerical: NumericalPosteriorUpdateConfig = field(
        default_factory=NumericalPosteriorUpdateConfig
    )

    def select(
        self,
        kind: PosteriorUpdateKind | None = None,
    ) -> MonteCarloPosteriorUpdateConfig | NumericalPosteriorUpdateConfig:
        selected = self.kind if kind is None else kind
        return cast(
            MonteCarloPosteriorUpdateConfig | NumericalPosteriorUpdateConfig,
            getattr(self, str(selected)),
        )

    def active(
        self,
    ) -> MonteCarloPosteriorUpdateConfig | NumericalPosteriorUpdateConfig:
        return self.select()


@dataclass
class DirichletThompsonSearchConfig:
    num_simulations: int = 32
    max_depth: int | None = None
    root_policy_support: RootPolicySupport = RootPolicySupport.all_legal
    policy_target_temperature: float = 1.0
    posterior_update: PosteriorUpdateConfig = field(
        default_factory=PosteriorUpdateConfig
    )

    def __post_init__(self) -> None:
        _require_ge(
            "search.dirichlet_thompson.num_simulations",
            self.num_simulations,
            0,
        )
        if self.max_depth is None:
            self.max_depth = self.num_simulations
        minimum_depth = 1 if self.num_simulations > 0 else 0
        _require_ge(
            "search.dirichlet_thompson.max_depth",
            self.max_depth,
            minimum_depth,
        )
        if (
            not math.isfinite(self.policy_target_temperature)
            or self.policy_target_temperature <= 0.0
        ):
            raise ValueError(
                "search.dirichlet_thompson.policy_target_temperature must be "
                "finite and > 0; got "
                f"{self.policy_target_temperature}."
            )


class BinnedSearchKind(StrEnum):
    """The searches on binned beliefs. Exactly one runs; nothing falls back from one to another."""

    # JAX search that shares equal positions at the same ply within each board. Any game.
    graph = "graph"
    # JAX search of one board, with a wave of new leaves per network call. Any game.
    single_tree = "single_tree"
    # JAX search with one tree per board (scacchi.dirichlet_mctx). Any game.
    tree = "tree"
    # The same trees as ``tree``, with the whole search step (descent, Hex move, expansion, backup)
    # as one CUDA kernel per simulation (scacchi.native_binned.search). Hex only.
    fused = "fused"
    # The Hex megakernel search with a position cache, early stopping and, in self-play, the
    # subtree kept between moves (scacchi.native_binned.search.fused_fast_search). Hex only.
    fast = "fast"


def _require_backup_kernel(name: str, value: str) -> None:
    if value not in {"xla", "cuda"}:
        raise ValueError(f"{name} must be xla or cuda")


@dataclass
class BinnedGraphSearchConfig:
    # Leaf candidates per board in one wave of network calls.
    width: int = 1
    # False gives every linked edge its own node: the matched tree control of the graph search.
    merge_transpositions: bool = True

    def __post_init__(self) -> None:
        _require_ge("search.binned_thompson.graph.width", self.width, 1)


@dataclass
class BinnedSingleTreeSearchConfig:
    # New leaves per network call. The search takes one board per device.
    width: int = 1
    # Which code runs the weighted-sum backup: "xla" (JAX) or "cuda" (scacchi.native_binned, the
    # same result; needs a CUDA GPU and at most 128 moves).
    backup_kernel: str = "xla"

    def __post_init__(self) -> None:
        _require_ge("search.binned_thompson.single_tree.width", self.width, 1)
        _require_backup_kernel("search.binned_thompson.single_tree.backup_kernel", self.backup_kernel)


@dataclass
class BinnedTreeSearchConfig:
    # Which code runs the weighted-sum backup: "xla" (JAX) or "cuda" (scacchi.native_binned, the
    # same result; needs a CUDA GPU, at most 128 moves and at most 129 atoms).
    backup_kernel: str = "xla"
    # Which code steps the environment when a leaf is expanded. "xla": the environment's own pgx step.
    # "cuda": scacchi.native_binned.go_rules, one kernel that returns the same state bit for bit, so
    # the trees are the same; pgx Go on boards up to 9x9 only.
    env_kernel: str = "xla"

    def __post_init__(self) -> None:
        _require_backup_kernel("search.binned_thompson.tree.backup_kernel", self.backup_kernel)
        if self.env_kernel not in {"xla", "cuda"}:
            raise ValueError("search.binned_thompson.tree.env_kernel must be xla or cuda")


@dataclass
class BinnedFusedSearchConfig:
    # Lane cohorts. 2 runs one half's network next to the other half's tree step (faster on large
    # batches). Trees then match the tree search only if cuDNN gives each position the same bits
    # at half the batch size, which depends on the convolution algorithm it picks.
    cohorts: int = 1

    def __post_init__(self) -> None:
        _require_ge("search.binned_thompson.fused.cohorts", self.cohorts, 1)


@dataclass
class BinnedFastSearchConfig:
    # Keep the searched subtree of the move that was played. Self-play only: a search that is called
    # one position at a time (evaluation) keeps nothing between moves and refuses this.
    subtree_reuse: bool = False
    position_cache: bool = True
    early_stop_prob: float = 0.96
    early_stop_evpi: float = 0.0
    min_stop_nodes: int = 10
    # Playout cap randomisation, self-play only: each move searches the full budget with this
    # probability and ``fast_simulations`` otherwise. 1.0 turns it off.
    playout_cap_prob: float = 1.0
    fast_simulations: int = 8

    def __post_init__(self) -> None:
        _require_ge("search.binned_thompson.fast.min_stop_nodes", self.min_stop_nodes, 1)
        _require_ge("search.binned_thompson.fast.fast_simulations", self.fast_simulations, 0)
        if not (0.0 <= float(self.early_stop_prob) <= 1.0):
            raise ValueError("search.binned_thompson.fast.early_stop_prob must be in [0, 1]")
        if not (0.0 <= float(self.early_stop_evpi) <= 1.0):
            raise ValueError("search.binned_thompson.fast.early_stop_evpi must be in [0, 1]")
        if not (0.0 < float(self.playout_cap_prob) <= 1.0):
            raise ValueError("search.binned_thompson.fast.playout_cap_prob must be in (0, 1]")


@dataclass
class BinnedThompsonSearchConfig:
    num_simulations: int = 32
    max_depth: int | None = None
    root_policy_support: RootPolicySupport = RootPolicySupport.all_legal
    policy_target_temperature: float = 1.0
    # "xla" evaluates the network with the flax module; "cuda" with the kernels in
    # scacchi.native_binned.network (AZBinnedNet, 128 channels, 6 blocks): same
    # precision, f32 sums in another order, so outputs match to bf16 rounding.
    # "fp8" and "int8" are the same kernels with the residual convolutions on
    # 8-bit inputs, e4m3 floats or integers (approximations, for search only;
    # training stays bf16). int8 is both closer to the bf16 network and faster;
    # see scacchi/native_binned/network.py.
    network_kernel: str = "xla"
    # Which search runs. The block with the same name holds its options; the other blocks are not read.
    # What a search needs from the game and the machine is checked when it is built
    # (scacchi.binned_search.check_binned_search), and an unmet need is an error.
    kind: BinnedSearchKind = BinnedSearchKind.graph
    graph: BinnedGraphSearchConfig = field(default_factory=BinnedGraphSearchConfig)
    single_tree: BinnedSingleTreeSearchConfig = field(default_factory=BinnedSingleTreeSearchConfig)
    tree: BinnedTreeSearchConfig = field(default_factory=BinnedTreeSearchConfig)
    fused: BinnedFusedSearchConfig = field(default_factory=BinnedFusedSearchConfig)
    fast: BinnedFastSearchConfig = field(default_factory=BinnedFastSearchConfig)

    def __post_init__(self) -> None:
        _require_ge("search.binned_thompson.num_simulations", self.num_simulations, 0)
        if self.max_depth is None:
            self.max_depth = self.num_simulations
        _require_ge("search.binned_thompson.max_depth", self.max_depth, int(self.num_simulations > 0))
        _require_gt("search.binned_thompson.policy_target_temperature", self.policy_target_temperature, 0.0)
        if self.network_kernel not in {
            "xla",
            "cuda",
            "fp8",
            "int8",
            "int8_14",
            "int8_fused",
            "mxfp8",
        }:
            raise ValueError("search.binned_thompson.network_kernel must be xla, cuda, fp8, int8, int8_14, int8_fused or mxfp8")


@dataclass
class SearchConfig:
    kind: SearchKind = SearchKind.gumbel
    policy: PolicySearchConfig = field(default_factory=PolicySearchConfig)
    gumbel: GumbelSearchConfig = field(default_factory=GumbelSearchConfig)
    dirichlet_thompson: DirichletThompsonSearchConfig = field(default_factory=DirichletThompsonSearchConfig)
    binned_thompson: BinnedThompsonSearchConfig = field(default_factory=BinnedThompsonSearchConfig)

    def active(self) -> PolicySearchConfig | GumbelSearchConfig | DirichletThompsonSearchConfig | BinnedThompsonSearchConfig:
        return cast(
            PolicySearchConfig | GumbelSearchConfig | DirichletThompsonSearchConfig | BinnedThompsonSearchConfig,
            getattr(self, str(self.kind)),
        )


@dataclass
class ActionCommitmentConfig:
    kind: ActionCommitmentType = ActionCommitmentType.posterior_argmax
    # None reuses the updater selected by Dirichlet Thompson search.
    posterior_update: PosteriorUpdateKind | None = None
    posterior_sample_temperature: float = 1.0
    # Optional ply-annealed sampling temperature (applied when step_count >= posterior_sample_temp_ply).
    posterior_sample_temp_late: float | None = None
    posterior_sample_temp_ply: int = 6

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.posterior_sample_temperature)
            or self.posterior_sample_temperature <= 0.0
        ):
            raise ValueError(
                "action_commitment.posterior_sample_temperature must be "
                "finite and > 0; got "
                f"{self.posterior_sample_temperature}."
            )
        if self.posterior_sample_temp_late is not None:
            if (
                not math.isfinite(self.posterior_sample_temp_late)
                or self.posterior_sample_temp_late <= 0.0
            ):
                raise ValueError(
                    "action_commitment.posterior_sample_temp_late must be "
                    f"finite and > 0; got {self.posterior_sample_temp_late}."
                )
        _require_ge("action_commitment.posterior_sample_temp_ply", self.posterior_sample_temp_ply, 0)


@dataclass
class SelfplayConfig:
    batch_size: int = 1024
    max_num_steps: int = 256
    persistent_envs: bool = False
    search: SearchConfig = field(default_factory=SearchConfig)
    action_commitment: ActionCommitmentConfig = field(
        default_factory=ActionCommitmentConfig
    )

    def __post_init__(self) -> None:
        _require_ge("selfplay.batch_size", self.batch_size, 1)


@dataclass
class QSupervisionConfig:
    action_set: QActionSet = (
        QActionSet.positive_search_evidence_or_solved
    )
    reduction: QPairReduction = (
        QPairReduction.mean_over_selected_state_action_pairs
    )


@dataclass
class TrainingLossConfig:
    policy_weight: float = 1.0
    value_dir_kl_weight: float = 0.0
    q_dir_kl_weight: float = 0.0
    value_outcome_weight: float = 0.0
    q_outcome_weight: float = 0.0
    q_supervision: QSupervisionConfig = field(
        default_factory=QSupervisionConfig
    )
    # ``full`` trains the coupled mean/dispersion score; ``mean`` ignores
    # concentration.
    dirichlet_loss_mode: DirichletLossMode = DirichletLossMode.full
    loss_mask_mode: LossMaskMode = LossMaskMode.search
    terminal_edge_targets: bool = False
    terminal_parent_targets: bool = False
    policy_target_mode: PolicyTargetMode = PolicyTargetMode.search

    def __post_init__(self) -> None:
        if self.dirichlet_loss_mode == DirichletLossMode.mean:
            warnings.warn(
                "training.losses.dirichlet_loss_mode='mean' discards "
                "Dirichlet concentration (evidence mass) and is inconsistent "
                "with the rigorous mathematical treatment documented in "
                "math.md. Use it only for comparisons or ablations, not for "
                "a real training run.",
                UserWarning,
                stacklevel=2,
            )
        for name, value in (
            ("training.losses.policy_weight", self.policy_weight),
            ("training.losses.value_dir_kl_weight", self.value_dir_kl_weight),
            ("training.losses.q_dir_kl_weight", self.q_dir_kl_weight),
            ("training.losses.value_outcome_weight", self.value_outcome_weight),
            ("training.losses.q_outcome_weight", self.q_outcome_weight),
        ):
            _require_gt(name, value, -1.0)

        # The outcome losses are for debugging only: they are not part of the
        # objective in math.md, so a training run must not use them.
        if self.value_outcome_weight != 0.0 or self.q_outcome_weight != 0.0:
            raise ValueError(
                "training.losses.value_outcome_weight and training.losses.q_outcome_weight must both be 0 "
                "(the outcome losses are debug-only and inconsistent with the objective in math.md); got "
                f"value_outcome_weight={self.value_outcome_weight}, q_outcome_weight={self.q_outcome_weight}."
            )

        # Only the search mask matches the objective in math.md: the Dirichlet
        # search targets do not depend on the game outcome. ``value`` keeps
        # only frames of finished games (dropping valid search targets and
        # biasing toward short games) and averages over frames with no search
        # target; ``pgx`` replicates the pgx AlphaZero surrogate loss.
        if self.loss_mask_mode != LossMaskMode.search:
            raise ValueError(
                "training.losses.loss_mask_mode must be 'search' (the 'value' and 'pgx' masks are "
                "debug-only and inconsistent with the objective in math.md); got "
                f"loss_mask_mode={self.loss_mask_mode!r}."
            )

    def active_dirichlet_weights(self) -> list[str]:
        weights = (
            ("value_dir_kl_weight", self.value_dir_kl_weight),
            ("q_dir_kl_weight", self.q_dir_kl_weight),
            ("value_outcome_weight", self.value_outcome_weight),
            ("q_outcome_weight", self.q_outcome_weight),
        )
        return [f"{name}={value}" for name, value in weights if value != 0.0]


@dataclass
class TrainingRegularizationConfig:
    # Historical name retained for configuration compatibility. With the
    # direct log-concentration head this is the finite categorical reference
    # concentration c_cat; it no longer clips model outputs.
    dirichlet_concentration_clip: float | None = 8.0

    def __post_init__(self) -> None:
        if (
            self.dirichlet_concentration_clip is not None
            and not math.isfinite(self.dirichlet_concentration_clip)
        ):
            raise ValueError(
                "training.regularization.dirichlet_concentration_clip must "
                "be finite when set; got "
                f"{self.dirichlet_concentration_clip}."
            )
        _require_gt(
            "training.regularization.dirichlet_concentration_clip",
            self.dirichlet_concentration_clip,
            0.0,
        )


class TrainingLoop(StrEnum):
    """How an iteration's self-play data becomes parameter updates. Exactly one runs."""

    # The minibatches are cut up front and every update computes the full loss with all of its
    # diagnostics (scacchi.loss.train). Any model, any number of devices.
    full = "full"
    # Each update gathers its own rows when it runs, the search targets are kept in bf16, and only
    # the last update of an iteration computes the diagnostics; the others compute the loss alone
    # (scacchi.loss.train_binned_fast). Binned models on one device.
    fast = "fast"


def game_balances_first_move(env_id: str) -> bool:
    """Whether evaluation gives each player the first move in exactly half of the games.

    It does on Hex and Go, whose states carry the player order that the evaluation sets, so the first-move
    advantage does not depend on coin flips and each player searches only the half where it is to move.
    Other games do not expose that order and keep their own random first mover.
    """
    return env_id == "hex" or env_id == "go" or env_id.startswith("go_")


def game_symmetry(env_id: str) -> str | None:
    """The symmetry of a game's board that training applies, or None for a game that has none here.

    Each game has its own: "rot180" is the 180-degree rotation of the Hex board (Z_2; its reflections
    swap the two players' goals), "d4" the eight symmetries of the Go board (D_4).
    """
    if env_id == "hex":
        return "rot180"
    if env_id == "go" or env_id.startswith("go_"):
        return "d4"
    return None


@dataclass
class TrainingConfig:
    batch_size: int = 4096
    max_updates_per_iter: int | None = None
    learning_rate: float = 0.001
    lr_decay_after_iters: int | None = None
    lr_decay_factor: float = 1.0
    grad_clip_norm: float | None = None
    muon_weight_decay: float = 0.0
    muon_lr_multiplier: float | None = None
    # Apply the game's own board symmetry to each minibatch (game_symmetry above says which).
    symmetry: bool = False
    # Passes over an iteration's data, each row in a different orientation. Needs symmetry.
    symmetry_epochs: int = 1
    loop: TrainingLoop = TrainingLoop.full
    losses: TrainingLossConfig = field(default_factory=TrainingLossConfig)
    regularization: TrainingRegularizationConfig = field(
        default_factory=TrainingRegularizationConfig
    )

    def __post_init__(self) -> None:
        _require_ge("training.batch_size", self.batch_size, 1)
        _require_ge("training.max_updates_per_iter", self.max_updates_per_iter, 1)
        _require_gt("training.learning_rate", self.learning_rate, 0.0)
        _require_gt("training.muon_lr_multiplier", self.muon_lr_multiplier, 0.0)
        _require_ge("training.lr_decay_after_iters", self.lr_decay_after_iters, 1)
        _require_gt("training.lr_decay_factor", self.lr_decay_factor, 0.0)
        _require_gt("training.grad_clip_norm", self.grad_clip_norm, 0.0)
        _require_ge("training.muon_weight_decay", self.muon_weight_decay, 0.0)
        _require_ge("training.symmetry_epochs", self.symmetry_epochs, 1)
        if not self.symmetry and self.symmetry_epochs != 1:
            raise ValueError(f"training.symmetry_epochs={self.symmetry_epochs} needs training.symmetry=true")


@dataclass
class EvalConfig:
    interval: int = 5
    batch_size: int = 16
    player_search: SearchConfig = field(default_factory=SearchConfig)
    baseline_search: SearchConfig = field(default_factory=SearchConfig)
    player_action_commitment: ActionCommitmentConfig = field(
        default_factory=ActionCommitmentConfig
    )
    baseline_action_commitment: ActionCommitmentConfig = field(
        default_factory=ActionCommitmentConfig
    )
    baseline: EvalBaseline = EvalBaseline.checkpoint
    baseline_id: str | None = None
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        _require_ge("eval.batch_size", self.batch_size, 1)


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "scacchi-az"


@dataclass
class LoggingConfig:
    interval: int = 1
    wandb: WandbConfig = field(default_factory=WandbConfig)
    jsonl_path: str | None = None


@dataclass
class CheckpointingConfig:
    # Zero disables periodic retention but still writes the mandatory final
    # checkpoint. Positive values retain that many periodic/final steps.
    max_to_keep: int | None = 3
    save_interval_steps: int = 50
    directory: str | None = None

    def __post_init__(self) -> None:
        _require_ge("checkpointing.max_to_keep", self.max_to_keep, 0)
        _require_ge("checkpointing.save_interval_steps", self.save_interval_steps, 1)


@dataclass
class TrainConfig:
    run: RunConfig = field(default_factory=RunConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    selfplay: SelfplayConfig = field(default_factory=SelfplayConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)

    def __post_init__(self) -> None:
        dirichlet_networks = {Network.aznet_dirichlet, Network.boardlaw_dirichlet}
        binned_networks = {
            Network.aznet_binned,
            Network.aznet_kata_conv,
            Network.aznet_kata_transformer,
            Network.aznet_inkling,
        }
        belief_networks = dirichlet_networks | binned_networks
        num_outcomes = self.env.resolved_num_outcomes()
        if self.training.loop == TrainingLoop.fast and self.model.network not in binned_networks:
            raise ValueError(
                f"training.loop=fast needs a binned network; got model.network={self.model.network!r}. "
                "Its updates compute the binned loss alone, so use training.loop=full for other networks."
            )
        if self.eval.interval > 0 and game_balances_first_move(self.env.id) and self.eval.batch_size % 2:
            raise ValueError(
                f"evaluation on {self.env.id} gives each player the first move in exactly half of the games "
                f"and needs an even eval.batch_size; got {self.eval.batch_size}"
            )
        if self.training.symmetry:
            if self.training.loop != TrainingLoop.fast:
                raise ValueError("training.symmetry=true needs training.loop=fast, the loop that applies it")
            if game_symmetry(self.env.id) is None:
                raise ValueError(f"training.symmetry=true: no board symmetry is defined for env.id={self.env.id!r} (Hex and Go have one)")
        active_weights = self.training.losses.active_dirichlet_weights()
        if self.model.network not in belief_networks and active_weights:
            weights = ", ".join(active_weights)
            raise ValueError(
                "Dirichlet loss weights require a Dirichlet network; "
                f"got network={self.model.network!r} with {weights}. Set these "
                "weights to 0.0 or use model.network='aznet_dirichlet' or "
                "model.network='boardlaw_dirichlet'."
            )
        for name, search in (
            ("selfplay.search", self.selfplay.search),
            ("eval.player_search", self.eval.player_search),
        ):
            if search.kind == SearchKind.binned_thompson:
                if self.model.network not in binned_networks:
                    raise ValueError(f"{name}.kind=binned_thompson requires a binned network")
            if self.model.network in binned_networks:
                if num_outcomes != 2:
                    raise ValueError("binned win-probability heads require env.num_outcomes=2")
                if search.kind not in {SearchKind.binned_thompson, SearchKind.policy}:
                    raise ValueError(f"{name} requires binned_thompson or policy search for binned heads")
            if search.kind == SearchKind.dirichlet_thompson:
                assert self.model.network in dirichlet_networks, (
                    f"{name}.kind={search.kind!r} requires "
                    "model.network='aznet_dirichlet' or "
                    "model.network='boardlaw_dirichlet'."
                )
        for name, search in (
            ("selfplay.search", self.selfplay.search),
            ("eval.player_search", self.eval.player_search),
            ("eval.baseline_search", self.eval.baseline_search),
        ):
            if search.kind != SearchKind.dirichlet_thompson:
                continue
            dirichlet = search.dirichlet_thompson
            numerical_update_selected = (
                dirichlet.posterior_update.kind == PosteriorUpdateKind.numerical
            )
            if numerical_update_selected and num_outcomes != 2:
                raise ValueError(
                    f"{name}.dirichlet_thompson numerical posterior update "
                    "requires env.num_outcomes=2; use monte_carlo for "
                    "non-binary outcome heads."
                )
        for name, search, commitment in (
            (
                "selfplay.action_commitment",
                self.selfplay.search,
                self.selfplay.action_commitment,
            ),
            (
                "eval.player_action_commitment",
                self.eval.player_search,
                self.eval.player_action_commitment,
            ),
            (
                "eval.baseline_action_commitment",
                self.eval.baseline_search,
                self.eval.baseline_action_commitment,
            ),
        ):
            if (
                commitment.posterior_update is not None
                and search.kind != SearchKind.dirichlet_thompson
            ):
                raise ValueError(
                    f"{name}.posterior_update requires "
                    "dirichlet_thompson search."
                )
            if search.kind != SearchKind.dirichlet_thompson:
                continue
            selected_update = (
                search.dirichlet_thompson.posterior_update.kind
                if commitment.posterior_update is None
                else commitment.posterior_update
            )
            if (
                selected_update == PosteriorUpdateKind.numerical
                and num_outcomes != 2
            ):
                raise ValueError(
                    f"{name} numerical posterior update requires "
                    "env.num_outcomes=2; use monte_carlo for non-binary "
                    "outcome heads."
                )
        losses = self.training.losses
        search_emits_categorical = (
            self.selfplay.search.kind == SearchKind.dirichlet_thompson
        )
        categorical_head_loss_active = (
            losses.dirichlet_loss_mode == DirichletLossMode.full
        ) and (
            (
                losses.value_dir_kl_weight > 0.0
                and (search_emits_categorical or losses.terminal_parent_targets)
            )
            or (
                losses.q_dir_kl_weight > 0.0
                and (search_emits_categorical or losses.terminal_edge_targets)
            )
        )
        if (
            categorical_head_loss_active
            and self.model.network in dirichlet_networks
            and self.training.regularization.dirichlet_concentration_clip is None
        ):
            raise ValueError(
                "full categorical dispersion training requires a finite "
                "training.regularization.dirichlet_concentration_clip to "
                "serve as the categorical reference concentration."
            )
        if self.eval.baseline == EvalBaseline.none and self.eval.interval != 0:
            raise ValueError("eval.baseline=none requires eval.interval=0.")


Config = TrainConfig


def _apply_config_aliases(cfg: DictConfig) -> DictConfig:
    aliased = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    if not isinstance(aliased, DictConfig):
        return cfg

    def copy_node(value: Any) -> Any:
        return OmegaConf.create(OmegaConf.to_container(value, resolve=False))

    training = aliased.get("training")
    if isinstance(training, DictConfig):
        losses = training.get("losses")
        if isinstance(losses, DictConfig):
            if "categorical_epsilon" in losses:
                losses.pop("categorical_epsilon")
                warnings.warn(
                    "training.losses.categorical_epsilon is deprecated and "
                    "ignored because categorical targets now use the finite "
                    "log-dispersion score.",
                    FutureWarning,
                    stacklevel=3,
                )
            old_fields = {
                "q_loss_weight_mode",
                "q_dir_kl_reduction",
            } & set(losses.keys())
            if old_fields and "q_supervision" in losses:
                fields = ", ".join(sorted(old_fields))
                raise ValueError(
                    "training.losses cannot mix q_supervision with deprecated "
                    f"Q-supervision fields: {fields}."
                )
            if old_fields:
                old_action_source = str(
                    losses.pop("q_loss_weight_mode", "policy")
                )
                old_reduction = str(
                    losses.pop("q_dir_kl_reduction", "weighted")
                )
                action_set = {
                    "evidence_mass": (
                        "positive_search_evidence_or_solved"
                    ),
                    "policy": (
                        "positive_posterior_policy_or_solved"
                    ),
                }.get(old_action_source)
                reduction = {
                    "masked_mean": (
                        "mean_over_selected_state_action_pairs"
                    ),
                    "weighted": (
                        "legacy_normalized_source_weighted_mean"
                    ),
                }.get(old_reduction)
                if action_set is None or reduction is None:
                    raise ValueError(
                        "cannot migrate deprecated Q-supervision fields "
                        "training.losses.q_loss_weight_mode="
                        f"{old_action_source!r}, "
                        "training.losses.q_dir_kl_reduction="
                        f"{old_reduction!r}."
                    )
                warnings.warn(
                    "training.losses.q_loss_weight_mode and "
                    "training.losses.q_dir_kl_reduction are deprecated; use "
                    "training.losses.q_supervision.action_set and "
                    "training.losses.q_supervision.reduction.",
                    FutureWarning,
                    stacklevel=3,
                )
                losses["q_supervision"] = {
                    "action_set": action_set,
                    "reduction": reduction,
                }

    selfplay = aliased.get("selfplay")
    if selfplay is None:
        aliased["selfplay"] = OmegaConf.create({})
        selfplay = aliased["selfplay"]
    eval_cfg = aliased.get("eval")
    if eval_cfg is None:
        aliased["eval"] = OmegaConf.create({})
        eval_cfg = aliased["eval"]

    search_alias = aliased.get("search")
    if search_alias is None and isinstance(selfplay, DictConfig) and "search" in selfplay:
        search_alias = selfplay["search"]
        aliased["search"] = copy_node(search_alias)
    if search_alias is None and isinstance(eval_cfg, DictConfig) and "player_search" in eval_cfg:
        search_alias = eval_cfg["player_search"]
        aliased["search"] = copy_node(search_alias)

    if search_alias is not None:
        if isinstance(selfplay, DictConfig) and "search" not in selfplay:
            selfplay["search"] = copy_node(search_alias)
        if isinstance(eval_cfg, DictConfig):
            if "player_search" not in eval_cfg:
                eval_cfg["player_search"] = copy_node(search_alias)
            if "baseline_search" not in eval_cfg:
                eval_cfg["baseline_search"] = copy_node(search_alias)
    elif isinstance(eval_cfg, DictConfig) and "player_search" in eval_cfg:
        if "baseline_search" not in eval_cfg:
            eval_cfg["baseline_search"] = copy_node(eval_cfg["player_search"])

    def migrate_action_commitment(
        owner: Any,
        *,
        commitment_name: str,
        search_name: str,
    ) -> None:
        if not isinstance(owner, DictConfig):
            return
        search = owner.get(search_name)
        legacy_temperature = None
        legacy_posterior_update = None
        if isinstance(search, DictConfig):
            legacy_temperature = search.pop(
                "posterior_sample_temperature",
                None,
            )
            dirichlet = search.get("dirichlet_thompson")
            if isinstance(dirichlet, DictConfig):
                legacy_action_estimator = dirichlet.pop(
                    "root_action_estimator",
                    None,
                )
                # Replay root behavior now follows the search updater.
                dirichlet.pop("root_policy_target_estimator", None)
                if legacy_action_estimator is not None:
                    legacy_posterior_update = {
                        "winner_mc": "monte_carlo",
                        "prefix_cdf": "numerical",
                    }.get(str(legacy_action_estimator))
                    if legacy_posterior_update is None:
                        raise ValueError(
                            "cannot migrate deprecated "
                            "root_action_estimator="
                            f"{legacy_action_estimator!r}."
                        )
        legacy_kind_name = f"{commitment_name}_type"
        legacy_kind = owner.pop(legacy_kind_name, None)
        if (
            legacy_kind is None
            and legacy_temperature is None
            and legacy_posterior_update is None
        ):
            return
        commitment = owner.get(commitment_name)
        if commitment is None:
            owner[commitment_name] = OmegaConf.create({})
            commitment = owner[commitment_name]
        if not isinstance(commitment, DictConfig):
            raise ValueError(f"{commitment_name} must be a mapping.")
        for field, value, legacy_field in (
            ("kind", legacy_kind, legacy_kind_name),
            (
                "posterior_sample_temperature",
                legacy_temperature,
                f"{search_name}.posterior_sample_temperature",
            ),
            ("posterior_update", legacy_posterior_update, "root_action_estimator"),
        ):
            if value is None:
                continue
            if field in commitment:
                raise ValueError(
                    f"cannot mix {commitment_name}.{field} with deprecated "
                    f"{legacy_field}."
                )
            commitment[field] = value

    play_modes = (
        (selfplay, "search", "action_commitment"),
        (eval_cfg, "player_search", "player_action_commitment"),
        (eval_cfg, "baseline_search", "baseline_action_commitment"),
    )
    for owner, search_name, commitment_name in play_modes:
        migrate_action_commitment(
            owner, commitment_name=commitment_name, search_name=search_name
        )
    top_level_search = aliased.get("search")
    if isinstance(top_level_search, DictConfig):
        top_level_search.pop("posterior_sample_temperature", None)
        top_level_dirichlet = top_level_search.get("dirichlet_thompson")
        if isinstance(top_level_dirichlet, DictConfig):
            top_level_dirichlet.pop("root_action_estimator", None)
            top_level_dirichlet.pop(
                "root_policy_target_estimator",
                None,
            )

    searches = [top_level_search] + [
        owner.get(search_name)
        for owner, search_name, _ in play_modes
        if isinstance(owner, DictConfig)
    ]
    for search in searches:
        if not isinstance(search, DictConfig):
            continue
        dirichlet_cfg = search.get("dirichlet_thompson")
        if not isinstance(dirichlet_cfg, DictConfig):
            continue
        if "num_simulations" in dirichlet_cfg and (
            "max_depth" not in dirichlet_cfg or dirichlet_cfg.get("max_depth") is None
        ):
            dirichlet_cfg["max_depth"] = dirichlet_cfg["num_simulations"]

    return aliased


def load_config(cfg: DictConfig) -> TrainConfig:
    cfg = _apply_config_aliases(cfg)
    merged = OmegaConf.merge(OmegaConf.structured(TrainConfig), cfg)
    return cast(TrainConfig, OmegaConf.to_object(merged))


def config_to_dict(config: TrainConfig) -> dict[str, Any]:
    container = OmegaConf.to_container(
        OmegaConf.structured(config),
        resolve=True,
        enum_to_str=True,
    )
    return cast(dict[str, Any], container)
