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
    # 2026-08-28 (lstm_39): adopted from the first hyperparameter re-search
    # run under the full current regime (GRU-D + seq2 + region-scale weighting
    # + log1p Nuclear + uncertainty weighting). The previous values were tuned
    # several architectural generations earlier -- crucially before
    # uncertainty weighting changed the loss scale, which left learning_rate
    # badly mistuned. Result vs the identical-config seed band
    # (R2_avg 0.9574-0.9590, MAE 1377-1395, RMSE 4401-4475):
    #   R2_avg 0.9690  (+0.010, ~5x the +/-0.002 seed-noise floor)
    #   R2_pooled 0.9765, MAE 1056.69 (-331, ~33x floor), RMSE 3667.92
    # All 9 targets improved, the largest gains on the two chronically worst
    # (Coal +0.023, Nuclear +0.021), and MAE now beats even the pre-merge
    # lstm_09 benchmark (1096.19) on a larger test set.
    #
    # Wall-clock: this is a bigger model (256/3 vs 128/2) but measured ~9s per
    # epoch vs ~11s for the old config -- i.e. NOT slower in practice. At this
    # scale GPU contention and data prep dominate over model size, so the
    # accuracy gain is effectively free in time terms.
    hidden_size: int = 256
    num_layers: int = 3
    dropout: float = 0.1
    bidirectional: bool = False

    # Categorical embeddings
    embedding_dim: int = 16

    # Dense layers after LSTM
    dense_hidden_size: int = 128
    dense_dropout: float = 0.0

    # Training parameters
    learning_rate: float = 0.005
    # 2026-08-14: bumped from 128. Model is tiny (~294K params) so small
    # batches were dominated by Python/kernel-launch overhead rather than GPU
    # compute -- GPU sat at ~11-12% utilization, ~191MB/15.3GB memory used.
    # Measured 3.5x faster wall-clock epochs at batch_size=2048 vs 128 (28.1s
    # -> 8.0s/epoch) with no sign of degraded convergence in a short 3-epoch
    # check. learning_rate left unchanged (tuned for the old batch size) --
    # (2026-08-28: the lr caveat below is now resolved -- learning_rate was
    # re-searched jointly with the rest under this batch size, landing at
    # 0.005. The "~294K params" figure above also predates the 256/3
    # architecture and is no longer accurate; batch_size=2048 was re-confirmed
    # as the right choice by that same search.)
    batch_size: int = 2048
    # NOTE (2026-08-28): lstm_39 hit this ceiling without ever early-stopping
    # (stopped_epoch=100, val_loss still improving), so raising it would very
    # likely gain more accuracy. Deliberately NOT raised: wall-clock is a real
    # constraint for this project -- the full pipeline is already ~20 min of
    # training plus preprocessing/test/plot per run, on a box shared with
    # other work, and every experiment this session cost a ~25-45 min cycle.
    # Revisit as its own isolated run (so the gain is attributable) when
    # there's time budget to spend.
    max_epochs: int = 100
    patience: int = 5
    final_patience: int = 20
    gradient_clip_val: float = 1.0

    # Device configuration
    devices: Union[int, List[int], str] = "auto"
    accelerator: str = "auto"

    # Optimizer
    optimizer: str = "adam"
    weight_decay: float = 1e-5

    # Scheduler
    # 2026-08-29 (lstm_40): cosine annealing adopted as default. T_max is set
    # to match max_epochs so the schedule completes one full half-cosine
    # (lr 0.005 -> ~0) rather than being truncated mid-anneal.
    #
    # vs lstm_39 (identical config, constant lr): R2_avg 0.9690 -> 0.9756
    # (~3x the +/-0.002 seed-noise floor), R2_pooled 0.9765 -> 0.9838,
    # MAE 1056.69 -> 838.72 (~22x the +/-10 floor), RMSE 3667.92 -> 3051.14.
    # First config on this branch to beat the pre-merge lstm_09 benchmark on
    # every metric (MAE 1096.19, RMSE 3370.79, R2_pooled 0.9804) -- and on a
    # larger test set (275,339 vs 238,468 rows).
    #
    # Why it helps this much, from the val_loss traces: under constant lr,
    # lstm_39 visibly REGRESSED late (e50 -7.07 -> e75 -6.57) before crawling
    # back to -7.27 at e99 -- the classic constant-step "noise ball", orbiting
    # the minimum at a radius set by lr. lstm_40 descends monotonically
    # (e50 -7.25 -> e75 -8.27 -> e90 -8.32) and the two only diverge sharply
    # from e75, exactly where cosine drops lr ~7x then ~40x. So the gain comes
    # from late-training refinement at small lr, not from early exploration.
    # Two compounding reasons it is larger than a textbook cosine gain:
    #   1. The search picked 0.005 as the best CONSTANT rate -- a compromise
    #      between early progress and late thrashing. Annealing removes that
    #      tradeoff, so cosine partly undoes a constraint the search faced.
    #   2. Uncertainty weighting makes the objective non-stationary (learnable
    #      per-target log_vars). Constant lr keeps perturbing both the weights
    #      and the task balance; annealing lets the log_vars settle, which
    #      stabilizes the objective being descended.
    # Consistent with (1): MAE gained ~22x the noise floor vs R2's ~3x --
    # annealing sharpened the bulk of typical predictions (what MAE measures)
    # rather than fixing outliers (what R2/RMSE are dominated by).
    #
    # SEED-NOISE FLOOR under this config, measured 2026-08-29 from three
    # identical runs (lstm_42/44/45, ML_IAM_SEED=0/1/2):
    #     R2_avg 0.9754-0.9775 (spread 0.0021)
    #     MAE     784.5-839.0  (spread 54.6)
    #     RMSE   2918.2-3051.0 (spread 132.8)
    # This is 3-5x WIDER than the pre-cosine floor (+/-0.002 / +/-10 / +/-40)
    # measured on lstm_32/33/34, so re-derive it after any material config
    # change rather than carrying an old number forward. Nothing below ~55 MAE
    # or ~133 RMSE should be called an improvement on a single seed.
    #
    # Ensembling (mean of these 3 seeds) was tested and NOT adopted: it gave
    # R2 +0.0005, MAE -42.0, RMSE -75.1 vs the best single seed -- all inside
    # the band above -- for 3x checkpoints, 3x inference compute and new
    # predict_lstm plumbing. Note it DID help substantially pre-cosine
    # (+0.007 R2, -258 MAE on lstm_32/33/34): cosine annealing converges each
    # run instead of leaving it orbiting the minimum, so it already removed
    # the run-to-run variance that ensembling used to exploit. The two
    # techniques address the same problem and the cheaper one wins.
    #
    # Side effect: it also converged and EARLY-STOPPED at epoch 92, where
    # lstm_39 hit the 100 ceiling still improving. That largely closes the
    # "raise max_epochs" question -- the schedule captured that gain without
    # spending more wall-clock (it used 8 fewer epochs).
    scheduler: Optional[str] = "cosine"
    scheduler_params: Dict[str, Any] = field(default_factory=lambda: {"T_max": 100})

    # Data processing
    # 2026-08-18: reverted 2->1 when upstream's bb80334 removed the whole
    # explicit-lag-feature mechanism (the seq_len=2 bump had existed only to
    # give scheduled sampling a within-sequence "past" to inject into).
    # 2026-08-23: bumped back to 2 -- re-tested as part of re-implementing
    # GRU-D (see use_grud_missingness below), which needs seq_len>=2 for its
    # hidden-state decay term to do anything (seq_len=1 gave GRU-D no history
    # to decay across -- see lstm_21 vs lstm_22). Combined with GRU-D +
    # region-scale loss weighting, seq_len=2 was confirmed again by the
    # 2026-08-28 hyperparameter re-search, which had seq_len in its space and
    # still chose 2. (The best result on this branch is now lstm_39 -- see the
    # architecture note at the top of this class -- not lstm_26.)
    sequence_length: int = 2  # Number of historical timesteps fed into the model
    # target_offset=1 (warm start) tested 2026-08-29 (lstm_41) and REJECTED:
    # worse than the identical target_offset=0 config (lstm_39) on every
    # metric -- R2_avg 0.9624 vs 0.9690, MAE 1130.59 vs 1056.69, RMSE 3960.87
    # vs 3667.92, all beyond the seed-noise floor. It also shrinks the usable
    # test set (256,890 vs 275,339 rows) since each sample then needs
    # seq_len + offset = 3 timesteps, so it costs data as well as accuracy.
    target_offset: int = 0  # Set 1 for warm start: reserves encoder context for future predictions (set 0 for cold start)
    mask_value: float = -1.0

    # Re-implementation of GRU-D (Che et al. 2018) missingness gating on top
    # of the current (post-lag-removal) simplified architecture -- decoupled
    # from the old lag-feature/scheduled-sampling mechanism that was removed
    # wholesale by upstream's bb80334, which was never itself tested in
    # isolation. Forces the model onto a step-by-step LSTM loop (input decay
    # toward last observed value + hidden-state decay, both scaled by
    # time-since-observed). Validated (lstm_22/25/26) to help once paired
    # with sequence_length>=2 above. See LSTMDataset/LSTMModel in
    # src/trainers/lstm_trainer.py.
    use_grud_missingness: bool = True

    # Which validation quantity drives early stopping and best-checkpoint
    # selection. "val_loss" is the training objective itself; "val_mse" is an
    # unweighted, equal-per-target masked MSE that ignores uncertainty
    # weighting and all sample/target weights (see
    # LSTMModel._plain_masked_mse).
    #
    # Why this is a real choice: decomposing lstm_45's saved checkpoint,
    # val_loss = precision-weighted MSE + 0.5*sum(log_vars) came to
    # -8.51 = +7.08 + (-15.59). The confidence/regularizer term carries about
    # twice the magnitude of the accuracy term, so val_loss can improve
    # because the model grew more *confident* rather than more *accurate* --
    # while being exactly what checkpoint selection optimizes. val_mse is
    # always logged either way, so the two can be compared post hoc.
    checkpoint_monitor: str = "val_loss"

    # Region-scale-aware loss weighting. Diagnostic on lstm_25 found
    # "World"-aggregate rows are only 3.8% of training data (vs 31-35% for
    # ISO3/R10) and the worst-performing scale for every target (R2 as low
    # as 0.79, vs 0.93-0.98 for ISO3/R5/R6/R10) -- the model was undertrained
    # on the rarest, largest-magnitude aggregation level. When True, each
    # row's masked-MSE contribution is multiplied by
    # REGION_SCALE_LOSS_WEIGHTS[row's Region_Scale] before averaging -- only
    # affects training/val loss (optimization + early stopping), never the
    # final evaluation metrics (those stay unweighted for comparability
    # across runs). Validated (lstm_26): World-scale R2 for Nuclear/Coal
    # rose 0.786->0.835/0.848, and the overall per-target-avg R2 rose
    # 0.9509->0.9577 vs the same regime without this weighting (lstm_25).
    # See LSTMDataset/LSTMModel in src/trainers/lstm_trainer.py.
    use_region_scale_loss_weighting: bool = True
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

    # Alternative basis for the weights above, derived from *error
    # contribution* rather than row frequency (2026-08-31).  Motivation: the
    # reported MAE is population-weighted (targets train per-capita and are
    # denormalized by multiplying back), so World is 3.9% of observations but
    # 23.6% of total absolute error -- the loss weighted it 3.04x while the
    # metric effectively weights it ~12x per observation.  Weight is
    # sqrt(MAE_scale / MAE_R10) measured on lstm_45, same gentle sqrt
    # convention as above.
    #
    # NOTE the derivations largely coincide.  Against R10, the three candidate
    # bases give:
    #     scale   frequency   error-contribution   population
    #     ISO3      1.11            0.86              0.81
    #     R10       1.00            1.00              1.00
    #     R6        1.82            1.30              1.32
    #     R5        1.33            1.34              1.42
    #     World     3.03            2.98              3.25
    # World -- the scale the diagnostic flagged -- lands at ~3 under all
    # three, because the rarest aggregation levels are also the largest ones.
    # So the shipped frequency weights are already near-optimal on the axis
    # the diagnostic criticized; the only material deltas are R6 (1.85->1.30)
    # and ISO3 (1.06->0.86).
    #
    # TESTED AND REJECTED (lstm_46, seed 0, vs lstm_42 at the same seed):
    #                   lstm_42(freq)  lstm_46(error)   delta   vs noise band
    #     R2 per-target     0.9756        0.9757       +0.0001      0.05x
    #     MAE             838.72        836.01         -2.71        0.05x
    #     RMSE           3051.14       3021.72        -29.42        0.22x
    # Every delta is inside the 3-seed noise band (0.0021 / 54.6 / 132.8),
    # and the scale-free metrics moved slightly the WRONG way (median
    # relative error 0.0672 -> 0.0674, per-capita MAE 0.8863 -> 0.8886).
    # R6 -- the scale whose weight changed most -- improved 956.8 -> 928.8
    # MAE, but the frequency-weight seeds span 912-957 there, so that too is
    # inside noise; its R2 (0.9767 vs a 0.9750-0.9759 seed band) is +0.0008
    # over the band on a single seed, too marginal to act on.
    #
    # Reading: the rejection is not "weighting doesn't matter" -- it is that
    # these two derivations are nearly the same weighting. Whatever headroom
    # exists at World is not reachable by reweighting a loss that already
    # weights World ~3x. Note also lstm_46 landed on top of lstm_42, the
    # WORST of the three frequency seeds; the seed spread (784-839 MAE)
    # dwarfs the treatment effect (-2.7), which is why this needed a
    # same-seed pairing rather than a compare-to-best.
    use_error_derived_region_scale_weights: bool = False
    region_scale_loss_weights_error_derived: Dict[str, float] = field(default_factory=lambda: {
        "ISO3": 0.86,
        "R10": 1.00,
        "R5": 1.34,
        "R6": 1.30,
        "World": 2.98,
    })

    # Per-country loss weighting. Per-trajectory eval harness (2026-08-26)
    # found IDN is the single worst-tracked ISO3 country by a wide margin
    # (median trajectory sMAPE 40.5%, vs 26.7% for the next real-sample
    # country BRA, down to 13.6-15.1% for the best-tracked -- USA/KOR/EU).
    # Composes with region_scale_loss_weights above (multiplied together)
    # rather than replacing it. Weight is sqrt(IDN_median_smape /
    # mean_of_major_countries_median_smape) = sqrt(40.5/21.9) ~= 1.36 --
    # same gentle sqrt convention as region_scale_loss_weights, deliberately
    # NOT the more aggressive raw-ratio convention target_loss_weights used
    # (that one produced a net-negative aggregate tradeoff, see lstm_29).
    # Off by default (no behavior change).
    use_region_loss_weighting: bool = False
    region_loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "IDN": 1.36,
    })

    # SHAP-guided auxiliary forecasting heads: extra small linear heads off
    # the same final LSTM hidden representation as the primary targets, each
    # forecasting one real driver feature's own value ONE STEP BEYOND the
    # input window (never the window's own last-timestep value -- that's
    # already a direct input feature, so predicting it back would be
    # circular/trivial and add no signal). Extensible: add more feature names
    # to shap_aux_head_features without further code changes -- each gets its
    # own output unit on the same aux head, sharing shap_aux_loss_weight.
    # Off by default; when off, forward()'s aux path is never exercised (no
    # behavior change). Always dropped at inference -- predict_lstm, the
    # saved checkpoint's usable output, and every reported evaluation metric
    # are unaffected regardless of this setting.
    #
    # SHELVED (2026-08-23): tried twice, negative both times. lstm_27 used
    # "Price|Carbon" (the #1 SHAP driver by a wide margin for every one of the
    # 9 targets) -> regressed vs lstm_26 (R2 0.9577->0.9554, MAE
    # 1383.50->1431.91), broadly across 7/9 targets. Diagnosed cause:
    # Price|Carbon is easy to forecast (naive one-step persistence already
    # gets R2=0.93 on it -- smooth, largely scenario-prescribed), so the aux
    # task converged fast and added interference without leftover signal to
    # regularize with. lstm_28 retried with "Capital Cost|Electricity|Solar|PV"
    # instead -- still a top-3-5 SHAP driver for nearly every target, but
    # genuinely hard to forecast (persistence R2=0.38) -- and it *also*
    # regressed (R2 0.9558/0.9627, MAE 1457.88, RMSE 4627.04 -- worse than
    # both lstm_26 and even lstm_27 on MAE/RMSE/pooled-R2). Two different
    # drivers, same negative outcome: the mechanism itself doesn't help on
    # this dataset/architecture, not just the choice of driver. Left in place
    # as a documented, working, off-by-default toggle rather than deleted --
    # not recommended to re-enable without a new hypothesis for why it would
    # help this time.
    use_shap_aux_heads: bool = False
    shap_aux_head_features: List[str] = field(default_factory=lambda: ["Capital Cost|Electricity|Solar|PV"])
    shap_aux_loss_weight: float = 0.2

    # Per-target loss weighting. Extends the same idea as region-scale
    # weighting (the one clearly successful reweighting so far) along a
    # different, still-unaddressed axis: Nuclear (R2=0.909) and Coal
    # (R2=0.939) remain the two worst-predicted targets under lstm_26 even
    # after region-scale weighting fixed the World-scale gap -- a genuine
    # target-difficulty imbalance, not a row-count imbalance. When True,
    # each target's masked-MSE contribution is multiplied by
    # TARGET_LOSS_WEIGHTS[that target] before averaging -- only affects
    # training/val loss (optimization + early stopping), never the final
    # evaluation metrics. Off by default (no behavior change).
    use_target_loss_weighting: bool = False
    # Weights are (1 - R2) / mean(1 - R2) computed from lstm_26's per-target
    # R2 breakdown -- proportional to each target's *share of total
    # unexplained variance* relative to the average target, so the hardest
    # targets (Nuclear, Coal) get upweighted and the easiest (Solar, Oil)
    # get downweighted, normalized so the average weight stays 1.0 (loss
    # magnitude roughly unchanged overall).
    target_loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "Primary Energy|Coal": 1.43,
        "Primary Energy|Gas": 1.07,
        "Primary Energy|Oil": 0.57,
        "Primary Energy|Solar": 0.45,
        "Primary Energy|Wind": 0.67,
        "Primary Energy|Nuclear": 2.14,
        "Emissions|CO2": 1.01,
        "Emissions|CH4": 0.81,
        "Emissions|N2O": 0.86,
    })

    # Uncertainty weighting (Kendall, Gal & Cipolla, "Multi-Task Learning
    # Using Uncertainty to Weigh Losses", CVPR 2018). A principled
    # alternative to target_loss_weights' hand-picked fixed multipliers --
    # which produced a net-negative aggregate tradeoff when tested (lstm_29:
    # Nuclear/Coal improved, but Oil/Solar/Wind/CH4 lost more in aggregate)
    # -- learns a per-target log-variance jointly with the rest of the
    # model, weighting each target's masked MSE by exp(-log_var) with a
    # 0.5*log_var regularizer (prevents the trivial all-zero-weight
    # collapse). Supersedes target_loss_weights when both are set (a
    # warning is logged; the fixed weights are ignored, not compounded).
    # Validated (lstm_32 vs lstm_30): 7/9 targets' R2 improved (only Coal
    # -0.010 and N2O -0.003 slipped), per-target-avg R2 rose 0.9578->0.9590
    # (best of any run), at a small cost in magnitude-weighted MAE/RMSE
    # (1364->1388 / 4414->4426). Interestingly it learned the OPPOSITE of
    # the hand-tuned lstm_29 weights -- down-weighting the noisy targets
    # (Coal/Nuclear/Solar) rather than up-weighting them -- and Nuclear
    # still improved, via reduced cross-task interference. Promoted to the
    # default. See LSTMModel._masked_mse.
    use_uncertainty_weighting: bool = True

    # FiLM conditioning (Perez et al. 2018). Aimed at the one failure mode
    # that survived the optimization wins: the model cannot produce
    # NON-MONOTONIC trajectories. Concretely (IDN / IMAGE 3.2 / SSP2-baseline,
    # lstm_40): actual Coal dips to 1852 by 2070 then rebounds to 6219 by
    # 2100, while the model draws a smooth rise straight through the trough
    # (+3923 at the worst point, 60% MAPE). Coal is also the worst target
    # overall (R2 0.9554) and has the highest trend-strength/error
    # correlation of any target (0.63).
    #
    # Hypothesis: Price|Carbon is the #1 SHAP driver for all 9 targets by a
    # 2-4x margin and behaves like a REGIME variable -- a carbon price
    # crossing a threshold changes the dynamics, not just the level -- yet it
    # currently enters as 1 of 84 equal input columns. FiLM lets it modulate
    # the shared representation multiplicatively instead:
    #     h' = (1 + gamma(c)) * h + beta(c)
    # The generator's output layer is zero-initialised, so this is an exact
    # identity at init and can only depart from the unconditioned model if
    # that reduces loss. Off by default. See LSTMModel._head/_film_cond.
    #
    # TESTED AND REJECTED (2026-08-29, lstm_43 vs lstm_42): it did NOT help the
    # thing it was built for. Coal, the target motivating the whole idea, got
    # slightly WORSE (R2 0.9685 -> 0.9670), as did Nuclear (-0.0047). Aggregate
    # was a wash within the seed-noise floor (R2_avg 0.9756 -> 0.9754,
    # R2_pooled 0.9838 -> 0.9841); the only move beyond noise was MAE
    # 838.72 -> 808.75 (~3x floor), and that came from Solar/Gas/CH4 -- targets
    # FiLM was not aimed at.
    #
    # Reading: the LSTM was evidently already extracting the carbon-price
    # regime signal adequately from the plain input vector, so giving it a
    # privileged multiplicative role added parameters without adding
    # information. Same lesson as the velocity features (also rejected):
    # handing this model an explicitly-computed signal it can already infer
    # changes nothing. Kept as a working off-by-default toggle.
    use_film_conditioning: bool = False
    film_conditioning_features: List[str] = field(default_factory=lambda: ["Price|Carbon"])
    film_hidden_size: int = 32

    # log1p target transform. Diagnostic (2026-08-26, per-trajectory eval
    # harness) found Primary Energy|Nuclear is uniquely zero-inflated (6.6%
    # exactly-zero rows, ~5x every other target) with a wide right tail
    # (p95/median=19.4x) -- and the model was predicting physically
    # impossible NEGATIVE nuclear output (down to -1002 PJ) on flat-zero
    # trajectories, plus large unstructured noise where the true value never
    # moves. Root cause: plain MSE on a linearly-scaled, heavily zero-
    # inflated/skewed target doesn't respect that shape. log1p (applied to
    # the per-capita-normalized value before scaler_y fit/transform, inverted
    # with expm1 right after scaler_y.inverse_transform -- see LSTMDataset
    # and predict_lstm) compresses the skew AND guarantees non-negative
    # predictions after inversion (expm1(anything) > -1), in one mechanism.
    # Extensible list: add more targets if the same zero-inflated shape shows
    # up elsewhere (Coal and Solar have the next-highest zero-fractions,
    # 1.2-1.4%, well below Nuclear's 6.6% -- not included by default).
    # Validated (lstm_30 vs lstm_26): Nuclear's negative-prediction rate fell
    # 6.93%->2.90% (worst case -3509->-376 PJ), median trajectory sMAPE fell
    # 44.5%->31.1%, p90 142.7%->111.1% -- with the aggregate metrics
    # essentially unchanged (R2=0.9578/0.9660 vs 0.9577/0.9663, MAE actually
    # improved 1383.50->1364.09). A clean, low-risk win with no observed
    # downside -- promoted to the default.
    use_log1p_target_transform: bool = True
    log1p_transform_targets: List[str] = field(default_factory=lambda: ["Primary Energy|Nuclear"])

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

    # Model architecture search space
    # 2026-08-28: modernized for the current regime (GRU-D + seq2 +
    # uncertainty weighting) -- the old space predated all of it. hidden_size
    # gains 256; learning_rate widens around the current 0.02 (uncertainty
    # weighting changed the loss scale entirely, so the old tuning is stale);
    # batch_size drops the 64/128 options (measured 3.5x slower wall-clock
    # per epoch with no accuracy benefit at this model size -- see the
    # 2026-08-14 batch_size=2048 note on LSTMTrainerConfig).
    hidden_size: List[int] = field(default_factory=lambda: [128, 256])
    num_layers: List[int] = field(default_factory=lambda: [2, 3])
    dropout: List[float] = field(default_factory=lambda: [0.1, 0.2])

    # Dense layers
    dense_hidden_size: List[int] = field(default_factory=lambda: [128])
    dense_dropout: List[float] = field(default_factory=lambda: [0.0])

    # Training parameters
    learning_rate: List[float] = field(default_factory=lambda: [0.005, 0.01, 0.02, 0.04])
    batch_size: List[int] = field(default_factory=lambda: [2048])
    weight_decay: List[float] = field(default_factory=lambda: [0.0, 1e-5])

    # Categorical embedding dimension
    embedding_dim: List[int] = field(default_factory=lambda: [8, 16])

    # Sequence length to search
    sequence_length: List[int] = field(default_factory=lambda: [2, 3])

    # Search configuration.
    # 2026-08-28: cut 48 -> 16. At ~6.5 min/trial, 48 trials is ~5.2h, and the
    # measured seed-to-seed noise floor on this setup is +/-0.002 R2 -- most of
    # those trials would differ by less than noise, i.e. unmeasurable. Random
    # search hits the top-5% region with probability 1-0.95^n: n=16 gives ~56%,
    # n=48 gives ~91%, at 3x the cost for distinctions we cannot resolve.
    # The space above is also trimmed to what's still genuinely open: dims
    # already settled empirically are fixed rather than re-searched
    # (batch_size=2048 -- 3.5x faster with no accuracy cost, 2026-08-14;
    # dense_hidden_size/dense_dropout -- stable across every run this session;
    # seq_len>=2 -- required for GRU-D's hidden-state decay, seq_len=1 measured
    # strictly worse in lstm_21). Leaves 4 open dims (hidden_size, num_layers,
    # learning_rate, embedding_dim) plus dropout/weight_decay/seq_len.
    search_iter_n: int = 16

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