from dataclasses import dataclass, field
from typing import Any, Dict, List, Union, Optional

from configs.data import CATEGORICAL_COLUMNS


@dataclass
class LSTMDatasetConfig:
    """Configuration for LSTM dataset feature separation."""

    def build_feature_groups(self, features: List[str]) -> Dict[str, List[str]]:
        """All features are exogenous u_t for LSTM with teacher forcing."""
        # ALL features are exogenous - observed at current timestep
        exogenous = ["Year", "DeltaYears"]
        indicator_cols = [f for f in features if f.endswith("_is_missing")]
        economic_indicators = [
            f for f in features
            if f not in (CATEGORICAL_COLUMNS + exogenous + indicator_cols)
        ]

        # ALL features are part of u_t (exogenous input)
        all_exogenous = exogenous + indicator_cols + economic_indicators

        return {
            "exogenous_features": all_exogenous,  # u_t - ALL features from dataset
            "static_categoricals": CATEGORICAL_COLUMNS,  # Static info
        }


@dataclass
class LSTMTrainerConfig:
    """Training configuration for LSTM model, following TFT pattern."""

    # Model architecture
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    bidirectional: bool = False

    # Categorical embeddings
    embedding_dim: int = 8

    # Dense layers after LSTM
    dense_hidden_size: int = 128
    dense_dropout: float = 0.0

    # Training parameters
    learning_rate: float = 0.02
    # 2026-08-14: bumped from 128. Model is tiny (~294K params) so small
    # batches were dominated by Python/kernel-launch overhead rather than GPU
    # compute -- GPU sat at ~11-12% utilization, ~191MB/15.3GB memory used.
    # Measured 3.5x faster wall-clock epochs at batch_size=2048 vs 128 (28.1s
    # -> 8.0s/epoch) with no sign of degraded convergence in a short 3-epoch
    # check. learning_rate left unchanged (tuned for the old batch size) --
    # a full run should confirm convergence quality holds; if not, revisit
    # learning_rate (e.g. linear/sqrt scaling with batch size) before
    # reverting the batch size itself.
    batch_size: int = 2048
    max_epochs: int = 100
    patience: int = 5
    final_patience: int = 20
    gradient_clip_val: float = 1.0

    # Device configuration
    devices: Union[int, List[int], str] = "auto"
    accelerator: str = "auto"

    # Optimizer
    optimizer: str = "adam"
    weight_decay: float = 0

    # Scheduler
    scheduler: Optional[str] = None
    scheduler_params: Dict[str, Any] = field(default_factory=dict)

    # Data processing
    # 2026-08-18: reverted 2->1. The seq_len=2 bump existed only to give
    # scheduled sampling a within-sequence "past" to inject into -- upstream's
    # bb80334 removed the whole explicit-lag-feature mechanism (scheduled
    # sampling, GRU-D-in-the-loop, lag injection all lived in the step-by-step
    # forward() path that no longer exists) after finding lag features hurt
    # accuracy even leak-free (R2=0.844 with vs 0.957 without, per-target-avg
    # metric). Reverted to upstream's tested default rather than carrying
    # sequence_length=2 forward for a rationale that no longer applies.
    # (2026-08-23: briefly bumped back to 2 to re-test GRU-D's hidden-state
    # decay term, which is a no-op at seq_len=1 -- see lstm_22. Reverted here
    # once that run's train phase had started.)
    sequence_length: int = 1  # Number of historical timesteps fed into the model
    target_offset: int = 0  # Set 1 for warm start: reserves encoder context for future predictions (set 0 for cold start)
    mask_value: float = -1.0

    # 2026-08-23: opt-in re-implementation of GRU-D (Che et al. 2018) missingness
    # gating on top of the current (post-lag-removal) simplified architecture --
    # decoupled from the old lag-feature/scheduled-sampling mechanism that was
    # removed wholesale by upstream's bb80334, which was never itself tested in
    # isolation. Off by default (no behavior change to the merged baseline);
    # forces the model onto a step-by-step LSTM loop (input decay toward last
    # observed value + hidden-state decay, both scaled by time-since-observed)
    # only when True. See LSTMDataset/LSTMModel in src/trainers/lstm_trainer.py.
    use_grud_missingness: bool = False

    # 2026-08-23: opt-in region-scale-aware loss weighting. Diagnostic on
    # lstm_25 found "World"-aggregate rows are only 3.8% of training data
    # (vs 31-35% for ISO3/R10) and the worst-performing scale for every
    # target (R2 as low as 0.79, vs 0.93-0.98 for ISO3/R5/R6/R10) -- the
    # model is effectively undertrained on the rarest, largest-magnitude
    # aggregation level. Off by default (no behavior change). When True,
    # each row's masked-MSE contribution is multiplied by
    # REGION_SCALE_LOSS_WEIGHTS[row's Region_Scale] before averaging --
    # only affects training/val loss (optimization + early stopping), never
    # the final evaluation metrics (those stay unweighted for comparability
    # across runs). See LSTMDataset/LSTMModel in src/trainers/lstm_trainer.py.
    use_region_scale_loss_weighting: bool = False
    # Weights are sqrt-inverse-frequency against training row share (R10 as
    # the majority-share reference): sqrt(share_R10 / share_scale). Gentler
    # than plain inverse-frequency to avoid a handful of World rows
    # dominating gradients / going unstable.
    region_scale_loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "ISO3": 1.06,
        "R10": 1.00,
        "R5": 1.33,
        "R6": 1.85,
        "World": 3.04,
    })

    # Early stopping
    monitor: str = "val_loss"
    mode: str = "min"

    # Logging
    log_every_n_steps: int = 10

    def build_optimizer_params(self) -> Dict[str, Any]:
        """Build optimizer parameters."""
        params = {
            "lr": self.learning_rate,
        }

        if self.optimizer.lower() == "adam":
            params["weight_decay"] = self.weight_decay
        elif self.optimizer.lower() == "sgd":
            params["momentum"] = self.scheduler_params.get("momentum", 0.9)
            params["weight_decay"] = self.weight_decay

        return params

    def build_scheduler_params(self) -> Optional[Dict[str, Any]]:
        """Build scheduler parameters."""
        if self.scheduler is None:
            return None

        base_params = {"optimizer": None}  # Will be set by trainer
        base_params.update(self.scheduler_params)

        return base_params


@dataclass
class LSTMSearchSpace:
    """Hyperparameter search space for LSTM model."""

    # Model architecture search space - heavily reduced for better coverage
    hidden_size: List[int] = field(default_factory=lambda: [64, 128])
    num_layers: List[int] = field(default_factory=lambda: [2, 3])
    dropout: List[float] = field(default_factory=lambda: [0.1, 0.2])

    # Dense layers
    dense_hidden_size: List[int] = field(default_factory=lambda: [64, 128])
    dense_dropout: List[float] = field(default_factory=lambda: [0.0, 0.1])

    # Training parameters - focused around optimal TFT values
    learning_rate: List[float] = field(default_factory=lambda: [0.01, 0.02])
    batch_size: List[int] = field(default_factory=lambda: [64, 128])
    weight_decay: List[float] = field(default_factory=lambda: [0.0, 1e-5])

    # Categorical embedding dimension
    embedding_dim: List[int] = field(default_factory=lambda: [4, 8, 16, 32])

    # Sequence length to search (reintroduced)
    sequence_length: List[int] = field(default_factory=lambda: [1, 2, 3, 4])

    # Search configuration
    search_iter_n: int = 48

    @property
    def param_dist(self) -> Dict[str, List]:
        """Get parameter distribution for sklearn ParameterSampler."""
        return {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "dense_hidden_size": self.dense_hidden_size,
            "dense_dropout": self.dense_dropout,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "embedding_dim": self.embedding_dim,
            "sequence_length": self.sequence_length,
        }


__all__ = [
    "LSTMDatasetConfig",
    "LSTMTrainerConfig",
    "LSTMSearchSpace",
]