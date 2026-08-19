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
    # 2026-08-14: bumped from 1 to 2 so scheduled sampling (see
    # use_scheduled_sampling below) has a genuine within-sequence "past" to
    # inject into -- at sequence_length=1 the training loop's single timestep
    # always has empty past_preds, so the injection condition can never fire
    # (same structural issue the inference rollout had before it was fixed to
    # feed full-group-length sequences; training uses a fixed short window
    # instead, so a small bump here rather than "full history" is the fix).
    sequence_length: int = 2  # Number of historical timesteps fed into the model
    target_offset: int = 0  # Set 1 for warm start: reserves encoder context for future predictions (set 0 for cold start)
    mask_value: float = -1.0

    # GRU-D-style missingness handling (Che et al. 2018): when True, continuous
    # features with a matching "<feature>_is_missing" column decay toward the
    # (scaled) mean and decay the hidden state, based on elapsed time (DeltaYears)
    # since each feature's last true observation, instead of being treated as a
    # plain median-imputed input. See LSTMModel for the decay implementation.
    use_grud_missingness: bool = True

    # Scheduled sampling (Bengio et al. 2015): when True, ramps a per-sample
    # probability (0 -> scheduled_sampling_max_prob, linear over
    # scheduled_sampling_ramp_epochs) of using the model's own prior-step
    # prediction instead of the ground-truth lag value during teacher-forced
    # training, so the model practices recovering from its own errors --
    # targets exposure bias in the autoregressive rollout. Off by default;
    # see LSTMModel.forward()'s sampling_prob / _scheduled_sampling_prob().
    use_scheduled_sampling: bool = True
    scheduled_sampling_max_prob: float = 0.5
    scheduled_sampling_ramp_epochs: int = 50

    # Smoothness regularization: penalizes the curvature (second difference)
    # across the model's own consecutive self-fed predictions during training,
    # discouraging the period-2 oscillation ("sawtooth") found in ~30% of
    # WITCH/IMAGE autoregressive rollouts, concentrated in Coal/Gas/CO2
    # (2026-08-14 investigation -- see LSTMModel.training_step()). Off by
    # default (0.0 = no behavior change).
    smoothness_weight: float = 0.0
    # Decoupled smoothness rollout (2026-08-14): when > 0 (and smoothness_weight
    # > 0), the training dataset also carries up to this many real future rows
    # per sample immediately after the base window, and the penalty is computed
    # over an autoregressive extension through them -- letting sequence_length
    # stay at its accuracy-optimal value (2, matching lstm_09) instead of having
    # to grow just to fit the penalty (see LSTMDataset.smoothness_rollout_steps,
    # LSTMModel._rollout_extension() -- built after lstm_11/12/13 showed a
    # same-window penalty's forced sequence_length increase cost more accuracy
    # than the penalty itself). When 0 (default) with smoothness_weight > 0,
    # falls back to the older same-window penalty (needs sequence_length >= 3).
    smoothness_rollout_steps: int = 0

    # 2026-08-14: superseding smoothness_weight, based on a follow-up spectral
    # diagnostic (experiments/diagnose_spectral_content.py) run after
    # lstm_11-14 all hurt rollout accuracy despite killing the sawtooth --
    # found that a sign-flip-based "alternation fraction" metric overstates
    # how much of some targets' trajectories (e.g. CO2) are genuinely
    # oscillation-dominated: high sign-flip rate but low actual energy at the
    # alternation frequency, vs. real trend curvature. A blanket curvature
    # penalty can't tell those apart, which is the likely reason lstm_14
    # (strongest, cleanest version of that penalty) also had by far the worst
    # rollout-accuracy regression. These two fields replace it:
    #   spectral_weight: penalizes only the Nyquist-frequency (period-2
    #     alternation) share of the lookahead rollout's spectral energy,
    #     leaving real low/mid-frequency trend content alone.
    #   extension_supervised_weight: real ground-truth MSE loss at each
    #     lookahead step (not just an unsupervised penalty) -- lstm_14 showed
    #     an unsupervised smoothness-only signal over a self-fed horizon
    #     teaches the model to collapse toward a flat trajectory rather than
    #     track real dynamics, since nothing there ever corrects it with a
    #     real target.
    # Both reuse smoothness_rollout_steps for the lookahead horizon length;
    # both off by default (0.0 = no behavior change). See training_step().
    spectral_weight: float = 0.0
    extension_supervised_weight: float = 0.0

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