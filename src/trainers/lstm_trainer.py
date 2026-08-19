"""LSTM trainer with PyTorch Lightning, following TFT patterns."""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

from configs.paths import RESULTS_PATH
from src.utils.utils import get_run_root
from configs.models import LSTMTrainerConfig, LSTMSearchSpace, LSTMDatasetConfig


def _infer_non_numeric_feature_columns(df: pd.DataFrame, features: List[str]) -> List[str]:
    """Return feature columns that are not numeric in the provided dataframe."""
    non_numeric: List[str] = []
    for col in features:
        if col not in df.columns:
            # Missing columns will be created as NaN later via reindex; treat as numeric.
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            non_numeric.append(col)
    return non_numeric


def _one_hot_encode_and_align_features(
    train_data: pd.DataFrame,
    other_data: List[pd.DataFrame],
    features: List[str],
) -> Tuple[pd.DataFrame, List[pd.DataFrame], List[str], List[str]]:
    """One-hot encode non-numeric feature columns based on train_data and align others.

    Returns:
      (encoded_train_data, encoded_other_data_list, encoded_feature_columns, non_numeric_feature_columns)
    """
    non_numeric_cols = _infer_non_numeric_feature_columns(train_data, features)
    if not non_numeric_cols:
        return train_data, other_data, features, []

    # Encode train
    X_train = train_data.reindex(columns=features)
    X_train_enc = pd.get_dummies(X_train, columns=non_numeric_cols, dummy_na=True)
    # Ensure stable float dtype for dummy columns; keep numeric columns as-is.
    for col in X_train_enc.columns:
        if X_train_enc[col].dtype == bool:
            X_train_enc[col] = X_train_enc[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(X_train_enc[col]):
            X_train_enc[col] = X_train_enc[col].astype(np.float32)

    encoded_features = list(X_train_enc.columns)
    encoded_train = pd.concat([train_data.drop(columns=features, errors="ignore"), X_train_enc], axis=1)

    encoded_others: List[pd.DataFrame] = []
    for df in other_data:
        X_other = df.reindex(columns=features)
        X_other_enc = pd.get_dummies(X_other, columns=non_numeric_cols, dummy_na=True)
        # Align to training columns (unknown categories become all-zeros)
        X_other_enc = X_other_enc.reindex(columns=encoded_features, fill_value=0.0)
        for col in X_other_enc.columns:
            if X_other_enc[col].dtype == bool:
                X_other_enc[col] = X_other_enc[col].astype(np.float32)
            elif pd.api.types.is_integer_dtype(X_other_enc[col]):
                X_other_enc[col] = X_other_enc[col].astype(np.float32)
        encoded_other = pd.concat([df.drop(columns=features, errors="ignore"), X_other_enc], axis=1)
        encoded_others.append(encoded_other)

    logging.warning(
        "Detected non-numeric LSTM features %s; applying one-hot encoding (%d -> %d columns)",
        non_numeric_cols,
        len(features),
        len(encoded_features),
    )

    return encoded_train, encoded_others, encoded_features, non_numeric_cols


class LSTMDataset(Dataset):
    """PyTorch Dataset for LSTM sequences with proper group handling like TFT."""

    def __init__(
        self,
        data: pd.DataFrame,
        features: List[str],
        targets: List[str],
        time_idx: str = "Step",
        group_ids: List[str] = None,
        sequence_length: int = 1,
        target_offset: int = 0,
        mask_value: float = -1.0,
        scaler_X: Optional[StandardScaler] = None,
        scaler_y: Optional[StandardScaler] = None,
        fit_scalers: bool = True,
        categorical_features: Optional[List[str]] = None,
        use_grud_missingness: bool = False,
        lag_indices: Optional[Dict[int, List[int]]] = None,
        smoothness_rollout_steps: int = 0,
    ):
        from configs.data import INDEX_COLUMNS
        from src.data.preprocess import observed_mask_columns
        self.sequence_length = sequence_length
        self.target_offset = target_offset
        self.mask_value = mask_value
        self.features = features
        self.targets = targets
        self.time_idx = time_idx
        self.group_ids = group_ids if group_ids is not None else INDEX_COLUMNS
        self.categorical_features = categorical_features or []
        self.use_grud_missingness = use_grud_missingness
        self.lag_indices = lag_indices or {}  # {lag_num: [feat_idx, ...]}
        # Decoupled smoothness-penalty rollout (see LSTMModel._rollout_extension /
        # training_step): when >0, each sample also carries up to this many real
        # future rows immediately following its base window (same group, same
        # precomputed feature/GRU-D arrays -- just sliced further), purely so the
        # smoothness penalty can be computed over a longer self-generated horizon
        # without needing sequence_length itself to grow (which costs real
        # accuracy -- see the lstm_11/12/13 experiments this was built to fix).
        # 0 (default) = no lookahead tensors built at all, zero memory/compute
        # cost, existing behavior unchanged.
        self.smoothness_rollout_steps = smoothness_rollout_steps

        # Separate continuous features (to be scaled) from categorical (kept as int codes)
        continuous_features = [f for f in features if f not in self.categorical_features]

        # Extract observed-target mask (per element)
        obs_cols = observed_mask_columns(targets)
        if all(c in data.columns for c in obs_cols):
            self._obs_mask = data[obs_cols].values.astype(np.float32)
        else:
            self._obs_mask = np.ones((len(data), len(targets)), dtype=np.float32)

        # Extract continuous features and targets
        X_cont = data[continuous_features].copy() if continuous_features else pd.DataFrame(index=data.index)
        y = data[targets].values.copy()
        # Fill NaN targets with 0 for scaling (mask handles loss weighting)
        y = np.where(np.isnan(y), 0.0, y)

        # Handle NaN values in continuous features
        X_cont_filled = X_cont.fillna(mask_value).astype(np.float32)

        # Extract categorical features as integer codes (no scaling)
        if self.categorical_features:
            X_cat = data[self.categorical_features].values.astype(np.int64)
        else:
            X_cat = np.empty((len(data), 0), dtype=np.int64)

        # Ensure y is 2D
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        # Initialize scalers if not provided
        if scaler_X is None:
            scaler_X = StandardScaler()
        if scaler_y is None:
            scaler_y = StandardScaler()

        # Fit and transform or just transform (only continuous features)
        if continuous_features:
            if fit_scalers:
                self.X_cont_scaled = scaler_X.fit_transform(X_cont_filled)
                self.y_scaled = scaler_y.fit_transform(y)
            else:
                self.X_cont_scaled = scaler_X.transform(X_cont_filled)
                self.y_scaled = scaler_y.transform(y)
        else:
            self.X_cont_scaled = np.empty((len(data), 0), dtype=np.float32)
            if fit_scalers:
                self.y_scaled = scaler_y.fit_transform(y)
            else:
                self.y_scaled = scaler_y.transform(y)

        self.X_cat = X_cat
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y

        # GRU-D (Che et al. 2018): for every continuous feature with a matching
        # "<feature>_is_missing" indicator column, compute per-row (mask, delta,
        # last-observed-value) so LSTMModel can decay the input toward the
        # (scaled) mean and decay the hidden state, based on elapsed real time
        # (DeltaYears) since that specific feature was last truly observed --
        # instead of silently trusting the train-median-imputed value.
        self.grud_feature_names: List[str] = []
        if self.use_grud_missingness:
            self.grud_feature_names = [
                f for f in continuous_features
                if f"{f}_is_missing" in continuous_features
            ]

        grud_dim = len(self.grud_feature_names)
        if grud_dim > 0:
            mask_full = np.stack(
                [1.0 - data[f"{f}_is_missing"].to_numpy(dtype=np.float32) for f in self.grud_feature_names],
                axis=1,
            )  # [n_rows, grud_dim], 1 = observed, 0 = missing
            delta_years = data["DeltaYears"].to_numpy(dtype=np.float32) if "DeltaYears" in data.columns else np.zeros(len(data), dtype=np.float32)
            col_positions = [continuous_features.index(f) for f in self.grud_feature_names]
            last_obs_full = np.zeros((len(data), grud_dim), dtype=np.float32)
            delta_full = np.zeros((len(data), grud_dim), dtype=np.float32)

            n_missing_cells = 0
            for _, group_data in data.groupby(self.group_ids):
                pos = [data.index.get_loc(i) for i in group_data.index]
                group_mask = mask_full[pos]
                group_gap = delta_years[pos]
                group_x = self.X_cont_scaled[pos][:, col_positions]

                last_obs = np.zeros(grud_dim, dtype=np.float32)
                delta_prev = np.zeros(grud_dim, dtype=np.float32)
                for t in range(len(pos)):
                    if t > 0:
                        observed_prev = group_mask[t - 1] == 1.0
                        delta_prev = np.where(observed_prev, group_gap[t], delta_prev + group_gap[t])
                    delta_full[pos[t]] = delta_prev
                    last_obs_full[pos[t]] = last_obs
                    observed_now = group_mask[t] == 1.0
                    last_obs = np.where(observed_now, group_x[t], last_obs)
                n_missing_cells += int((group_mask == 0.0).sum())

            self.grud_mask_full = mask_full
            self.grud_delta_full = delta_full
            self.grud_last_obs_full = last_obs_full

            total_cells = len(data) * grud_dim
            logging.info(
                "GRU-D missingness handling ENABLED: decay applied to %d/%d continuous features "
                "(%d/%d cells, %.1f%% missing in this split)",
                grud_dim, len(continuous_features), n_missing_cells, total_cells,
                100.0 * n_missing_cells / total_cells if total_cells else 0.0,
            )
        else:
            self.grud_mask_full = np.empty((len(data), 0), dtype=np.float32)
            self.grud_delta_full = np.empty((len(data), 0), dtype=np.float32)
            self.grud_last_obs_full = np.empty((len(data), 0), dtype=np.float32)
            if self.use_grud_missingness:
                logging.warning(
                    "GRU-D missingness handling requested but no continuous feature has a matching "
                    "'<feature>_is_missing' column; decay will be a no-op."
                )

        # Create sequences WITHIN groups (like TFT)
        self.X_sequences = []       # continuous features (scaled)
        self.cat_sequences = []     # categorical indices (unscaled)
        self.y_sequences = []
        self.target_obs = []        # per-target observed mask
        self.masks = []
        self.grud_masks = []        # GRU-D observed/missing mask per feature
        self.grud_deltas = []       # GRU-D time-since-last-observed per feature
        self.grud_last_obs = []     # GRU-D last true observed value per feature
        self.group_info = []
        build_lookahead = self.smoothness_rollout_steps > 0
        if build_lookahead:
            self.lookahead_x = []
            self.lookahead_cat = []
            self.lookahead_grud_masks = []
            self.lookahead_grud_deltas = []
            self.lookahead_grud_last_obs = []
            self.lookahead_valid = []
            self.lookahead_y = []            # real targets at each lookahead step (supervision)
            self.lookahead_target_obs = []    # per-step, per-target observed mask

        # Group by the group_ids columns
        for group_name, group_data in data.groupby(self.group_ids):
            group_indices = group_data.index
            group_size = len(group_data)

            # Number of possible sequences respecting target_offset
            max_start = group_size - (sequence_length + target_offset) + 1
            if max_start < 1:
                # Not enough data in this group for a single sequence with given offset; skip
                continue

            for i in range(max_start):
                start_idx = group_indices[i]
                target_idx = group_indices[i + sequence_length - 1 + target_offset]

                start_pos = data.index.get_loc(start_idx)
                target_pos = data.index.get_loc(target_idx)

                # Extract sequence (historical context)
                x_seq = self.X_cont_scaled[start_pos:start_pos + sequence_length]
                cat_seq = self.X_cat[start_pos:start_pos + sequence_length]
                # Target is offset ahead of sequence end
                y_seq = self.y_scaled[target_pos]

                # Create mask for padded values
                mask_data = X_cont_filled.iloc[start_pos:start_pos + sequence_length]
                mask = (mask_data != mask_value).all(axis=1) if len(continuous_features) > 0 else pd.Series(True, index=mask_data.index)

                self.X_sequences.append(torch.FloatTensor(x_seq))
                self.cat_sequences.append(torch.LongTensor(cat_seq))
                self.y_sequences.append(torch.FloatTensor(y_seq))
                self.target_obs.append(torch.FloatTensor(self._obs_mask[target_pos]))
                self.masks.append(torch.FloatTensor(mask.values if hasattr(mask, 'values') else [mask]))
                self.grud_masks.append(torch.FloatTensor(self.grud_mask_full[start_pos:start_pos + sequence_length]))
                self.grud_deltas.append(torch.FloatTensor(self.grud_delta_full[start_pos:start_pos + sequence_length]))
                self.grud_last_obs.append(torch.FloatTensor(self.grud_last_obs_full[start_pos:start_pos + sequence_length]))
                self.group_info.append(group_name)

                if build_lookahead:
                    # Real rows immediately after the base window, same group,
                    # up to smoothness_rollout_steps of them (fewer near the
                    # group's end) -- zero-padded to a fixed length with a
                    # companion valid mask so batching stays regular.
                    la_start = start_pos + sequence_length
                    n_avail = max(0, min(self.smoothness_rollout_steps, group_size - (i + sequence_length)))
                    K = self.smoothness_rollout_steps
                    la_x = np.zeros((K, self.X_cont_scaled.shape[1]), dtype=np.float32)
                    la_cat = np.zeros((K, self.X_cat.shape[1]), dtype=np.int64)
                    la_gm = np.zeros((K, self.grud_mask_full.shape[1]), dtype=np.float32)
                    la_gd = np.zeros((K, self.grud_delta_full.shape[1]), dtype=np.float32)
                    la_go = np.zeros((K, self.grud_last_obs_full.shape[1]), dtype=np.float32)
                    la_valid = np.zeros(K, dtype=np.float32)
                    la_y = np.zeros((K, self.y_scaled.shape[1]), dtype=np.float32)
                    la_obs = np.zeros((K, self._obs_mask.shape[1]), dtype=np.float32)
                    if n_avail > 0:
                        la_x[:n_avail] = self.X_cont_scaled[la_start:la_start + n_avail]
                        la_cat[:n_avail] = self.X_cat[la_start:la_start + n_avail]
                        la_gm[:n_avail] = self.grud_mask_full[la_start:la_start + n_avail]
                        la_gd[:n_avail] = self.grud_delta_full[la_start:la_start + n_avail]
                        la_go[:n_avail] = self.grud_last_obs_full[la_start:la_start + n_avail]
                        la_valid[:n_avail] = 1.0
                        la_y[:n_avail] = self.y_scaled[la_start:la_start + n_avail]
                        la_obs[:n_avail] = self._obs_mask[la_start:la_start + n_avail]
                    self.lookahead_y.append(torch.FloatTensor(la_y))
                    self.lookahead_target_obs.append(torch.FloatTensor(la_obs))
                    self.lookahead_x.append(torch.FloatTensor(la_x))
                    self.lookahead_cat.append(torch.LongTensor(la_cat))
                    self.lookahead_grud_masks.append(torch.FloatTensor(la_gm))
                    self.lookahead_grud_deltas.append(torch.FloatTensor(la_gd))
                    self.lookahead_grud_last_obs.append(torch.FloatTensor(la_go))
                    self.lookahead_valid.append(torch.FloatTensor(la_valid))

        self.X_sequences = torch.stack(self.X_sequences)
        self.cat_sequences = torch.stack(self.cat_sequences)
        self.y_sequences = torch.stack(self.y_sequences)
        self.target_obs = torch.stack(self.target_obs)
        self.masks = torch.stack(self.masks)
        self.grud_masks = torch.stack(self.grud_masks)
        self.grud_deltas = torch.stack(self.grud_deltas)
        self.grud_last_obs = torch.stack(self.grud_last_obs)
        if build_lookahead:
            self.lookahead_x = torch.stack(self.lookahead_x)
            self.lookahead_cat = torch.stack(self.lookahead_cat)
            self.lookahead_grud_masks = torch.stack(self.lookahead_grud_masks)
            self.lookahead_grud_deltas = torch.stack(self.lookahead_grud_deltas)
            self.lookahead_grud_last_obs = torch.stack(self.lookahead_grud_last_obs)
            self.lookahead_valid = torch.stack(self.lookahead_valid)
            self.lookahead_y = torch.stack(self.lookahead_y)
            self.lookahead_target_obs = torch.stack(self.lookahead_target_obs)

    def __len__(self):
        return len(self.X_sequences)

    def __getitem__(self, idx):
        item = {
            'x': self.X_sequences[idx],
            'cat': self.cat_sequences[idx],
            'y': self.y_sequences[idx],
            'target_obs': self.target_obs[idx],
            'mask': self.masks[idx],
            'grud_mask': self.grud_masks[idx],
            'grud_delta': self.grud_deltas[idx],
            'grud_last_obs': self.grud_last_obs[idx],
            'group': self.group_info[idx]
        }
        if self.smoothness_rollout_steps > 0:
            item.update({
                'lookahead_x': self.lookahead_x[idx],
                'lookahead_cat': self.lookahead_cat[idx],
                'lookahead_grud_mask': self.lookahead_grud_masks[idx],
                'lookahead_grud_delta': self.lookahead_grud_deltas[idx],
                'lookahead_grud_last_obs': self.lookahead_grud_last_obs[idx],
                'lookahead_valid': self.lookahead_valid[idx],
                'lookahead_y': self.lookahead_y[idx],
                'lookahead_target_obs': self.lookahead_target_obs[idx],
            })
        return item


class LSTMModel(LightningModule):
    """PyTorch Lightning LSTM model."""

    def __init__(
        self,
        exogenous_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        output_size: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
        dense_hidden_size: int = 64,
        dense_dropout: float = 0.0,
        learning_rate: float = 0.001,
        optimizer: str = "adam",
        weight_decay: float = 0.0,
        scheduler: Optional[str] = None,
        scheduler_params: Optional[Dict] = None,
        mask_value: float = -1.0,
        target_offset: int = 1,
        num_model_families: int = 0,
        num_regions: int = 0,
        embedding_dim: int = 8,
        use_grud_missingness: bool = False,
        grud_feature_indices: Optional[List[int]] = None,
        lag_indices: Optional[Dict[int, List[int]]] = None,
        lag_feedback_alpha: Optional[float] = None,
        use_scheduled_sampling: bool = False,
        scheduled_sampling_max_prob: float = 0.5,
        scheduled_sampling_ramp_epochs: int = 50,
        smoothness_weight: float = 0.0,
        spectral_weight: float = 0.0,
        extension_supervised_weight: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.exogenous_size = exogenous_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.mask_value = mask_value
        self.target_offset = target_offset
        self.num_model_families = num_model_families
        self.num_regions = num_regions
        self.embedding_dim = embedding_dim

        # Lag-feature indices: {lag_num: [feat_idx, ...]} — positions of
        # prev_*  / prev{N}_* columns in the continuous feature vector.
        # During autoregressive inference these positions are overwritten
        # with the model's own predictions instead of ground-truth values.
        self.lag_indices = lag_indices or {}
        self.has_lag_features = bool(self.lag_indices)

        # Optional EMA damping applied to the model's own predictions before
        # they're fed back in as the next step's lag features during
        # autoregressive inference (not used during teacher-forced training).
        # None (default) = raw feedback, unchanged prior behavior. When set
        # (0 < alpha <= 1), smoothed_t = alpha*pred_t + (1-alpha)*smoothed_{t-1}
        # -- lower alpha damps more. Experimental knob for taming autoregressive
        # oscillation/divergence; see LSTMModel.forward().
        self.lag_feedback_alpha = lag_feedback_alpha

        # Scheduled sampling (Bengio et al.): during teacher-forced training,
        # ramp a per-sample probability of using the model's own prior-step
        # prediction instead of the ground-truth lag value, so the model
        # practices recovering from its own errors instead of only ever
        # seeing ground truth -- exposure bias mitigation for the
        # autoregressive rollout. Off by default (prob always 0 -> identical
        # to prior behavior). See forward()'s sampling_prob and
        # _scheduled_sampling_prob().
        self.use_scheduled_sampling = use_scheduled_sampling
        self.scheduled_sampling_max_prob = scheduled_sampling_max_prob
        self.scheduled_sampling_ramp_epochs = scheduled_sampling_ramp_epochs
        if self.use_scheduled_sampling:
            logging.info(
                "LSTMModel: scheduled sampling ENABLED (ramps to max_prob=%.2f over %d epochs)",
                scheduled_sampling_max_prob, scheduled_sampling_ramp_epochs,
            )

        # Smoothness regularization (curvature/second-difference penalty on the
        # model's own multi-step self-fed rollout during training): discourages
        # the period-2 oscillation ("sawtooth") found in ~30% of WITCH/IMAGE
        # autoregressive rollouts, concentrated in Coal/Gas/CO2 (2026-08-14
        # investigation) -- distinct from lag_feedback_alpha (an inference-time
        # EMA on fed-back predictions, tested and found ineffective on this
        # exact issue) in that this is a training-time loss term, shaping the
        # learned dynamics themselves rather than post-hoc damping them.
        # Requires sequence_length >= 3 (needs 3 consecutive self-generated
        # predictions to form one second difference) and the step-by-step path
        # (GRU-D and/or scheduled sampling enabled) -- see training_step().
        # Off by default (0.0 = no behavior change).
        self.smoothness_weight = smoothness_weight

        # Spectral penalty + extension-step supervision (2026-08-14, superseding
        # the plain smoothness_weight curvature penalty above): applied on the
        # same decoupled lookahead rollout as smoothness_weight (see
        # LSTMDataset.smoothness_rollout_steps, LSTMModel._rollout_extension()),
        # but two changes based on a follow-up spectral diagnostic:
        #   1. extension_supervised_weight: real ground-truth MSE loss at each
        #      lookahead step, not just an unsupervised penalty on the model's
        #      own output -- the lstm_14 experiment showed an unsupervised
        #      smoothness-only signal over a self-fed horizon teaches the model
        #      to collapse toward a flat trajectory (trivially minimizes
        #      curvature) rather than track real dynamics, since it never gets
        #      corrected by real targets during that self-fed segment.
        #   2. spectral_weight: penalizes only the Nyquist-frequency (period-2
        #      alternation) share of the lookahead rollout's spectral energy,
        #      instead of raw curvature -- a diagnostic (see
        #      experiments/diagnose_spectral_content.py) found the sawtooth's
        #      apparent prevalence by a sign-flip-counting metric is misleading
        #      for some targets (e.g. CO2): high sign-flip rate but low actual
        #      alternation-frequency energy, meaning a blanket curvature penalty
        #      (smoothness_weight) was likely suppressing real trend curvature
        #      on those targets rather than the fake oscillation, which is the
        #      leading explanation for why lstm_11-14 all hurt rollout accuracy.
        # Both off by default (0.0 = no behavior change); see training_step().
        self.spectral_weight = spectral_weight
        self.extension_supervised_weight = extension_supervised_weight

        # Register placeholder buffers so load_from_checkpoint can find them.
        # Actual values are set by set_lag_scale_buffers() after construction.
        if self.has_lag_features:
            n = sum(len(v) for v in self.lag_indices.values())
            self.register_buffer("_lag_x_indices", torch.zeros(n, dtype=torch.long))
            self.register_buffer("_lag_y_indices", torch.zeros(n, dtype=torch.long))
            self.register_buffer("_lag_nums", torch.zeros(n, dtype=torch.long))
            self.register_buffer("_lag_scale", torch.zeros(n, dtype=torch.float32))
            self.register_buffer("_lag_offset", torch.zeros(n, dtype=torch.float32))
            self._max_lag = max(self.lag_indices.keys())

        # Categorical embeddings
        self.has_embeddings = num_model_families > 0 or num_regions > 0
        total_embedding_size = 0
        if num_model_families > 0:
            self.model_family_embedding = nn.Embedding(num_model_families, embedding_dim)
            total_embedding_size += embedding_dim
        if num_regions > 0:
            self.region_embedding = nn.Embedding(num_regions, embedding_dim)
            total_embedding_size += embedding_dim

        # LSTM layer — lag features are already part of exogenous_size
        lstm_input_size = exogenous_size + total_embedding_size
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )

        # Determine LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        # Dense layers for target prediction
        self.dense = nn.Sequential(
            nn.Linear(lstm_output_size, dense_hidden_size),
            nn.ReLU(),
            nn.Dropout(dense_dropout),
            nn.Linear(dense_hidden_size, output_size)
        )

        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.scheduler_name = scheduler
        self.scheduler_params = scheduler_params or {}

        # GRU-D-style missingness handling (Che et al. 2018). gamma_x is a
        # diagonal (per-feature) decay applied to the input toward the scaled
        # mean (0); gamma_h is a full Linear decay applied to the hidden state
        # before each LSTM step. Both use gamma = exp(-relu(W*delta + b)), so
        # delta=0 (just observed) gives gamma=1 (no decay) and larger gaps
        # decay toward 0.
        grud_feature_indices = grud_feature_indices or []
        self.use_grud_missingness = use_grud_missingness and len(grud_feature_indices) > 0
        self.grud_feature_dim = len(grud_feature_indices)
        if self.use_grud_missingness:
            self.register_buffer(
                "grud_feature_indices", torch.tensor(grud_feature_indices, dtype=torch.long)
            )
            self.grud_gamma_x_weight = nn.Parameter(torch.zeros(self.grud_feature_dim))
            # Bias starts slightly positive (not exactly 0) so the ReLU's input isn't
            # pinned at its exact kink -- at w=0, b=0, relu(w*delta+b)=relu(0)=0 for
            # every delta, and PyTorch's relu grad at input==0 is 0, so gradients would
            # never reach gamma_x_weight/bias. A small positive bias keeps gamma_x~1
            # (near-zero decay) at init while unblocking gradient flow immediately.
            self.grud_gamma_x_bias = nn.Parameter(torch.full((self.grud_feature_dim,), 0.01))
            self.grud_gamma_h = nn.Linear(self.grud_feature_dim, hidden_size)
            logging.info(
                "LSTMModel: GRU-D-style input/hidden decay ENABLED (%d decayed features, hidden_size=%d)",
                self.grud_feature_dim, hidden_size,
            )
        elif use_grud_missingness:
            logging.warning(
                "LSTMModel: use_grud_missingness=True but grud_feature_indices is empty; decay disabled."
            )

    def set_lag_scale_buffers(self, scaler_X: StandardScaler, scaler_y: StandardScaler):
        """Precompute conversion factors to map y-scaled predictions to X-scaled lag space.

        For each lag column at feature index ``i`` corresponding to target ``j``:
          x_scaled[i] = pred_y_scaled[j] * scale[j] + offset[j]
        where
          scale  = y_std[j] / x_std[i]
          offset = (y_mean[j] - x_mean[i]) / x_std[i]

        Called once after model construction when lag_indices is non-empty.
        """
        if not self.lag_indices:
            return

        x_mean = scaler_X.mean_
        x_std = scaler_X.scale_
        y_mean = scaler_y.mean_
        y_std = scaler_y.scale_

        # Build (n_lag_positions, ) tensors in the order they'll be used.
        # Also build a flat index list for efficient scatter.
        all_x_indices: List[int] = []   # feature indices in x
        all_y_indices: List[int] = []   # target indices in y (0..output_size-1)
        all_lags: List[int] = []        # lag number for each entry

        for lag_num in sorted(self.lag_indices.keys()):
            feat_indices = self.lag_indices[lag_num]
            for target_j, feat_i in enumerate(feat_indices):
                all_x_indices.append(feat_i)
                all_y_indices.append(target_j)
                all_lags.append(lag_num)

        scales = []
        offsets = []
        for feat_i, target_j in zip(all_x_indices, all_y_indices):
            s = y_std[target_j] / x_std[feat_i]
            o = (y_mean[target_j] - x_mean[feat_i]) / x_std[feat_i]
            scales.append(s)
            offsets.append(o)

        self.register_buffer("_lag_x_indices", torch.tensor(all_x_indices, dtype=torch.long))
        self.register_buffer("_lag_y_indices", torch.tensor(all_y_indices, dtype=torch.long))
        self.register_buffer("_lag_nums", torch.tensor(all_lags, dtype=torch.long))
        self.register_buffer("_lag_scale", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("_lag_offset", torch.tensor(offsets, dtype=torch.float32))
        # Max lag determines how many past predictions to keep
        self._max_lag = max(self.lag_indices.keys())

    def _embed_categoricals(self, cat_indices):
        """Compute embedding vectors from categorical indices.

        Column ordering follows CATEGORICAL_COLUMNS = ['Region', 'Model_Family']:
          col 0 = Region, col 1 = Model_Family

        Args:
            cat_indices: [batch_size, seq_len, num_cat_features] LongTensor

        Returns:
            [batch_size, seq_len, total_embedding_size] FloatTensor, or None if no embeddings.
        """
        if not self.has_embeddings:
            return None

        parts = []
        col = 0
        if self.num_regions > 0:
            parts.append(self.region_embedding(cat_indices[:, :, col]))
            col += 1
        if self.num_model_families > 0:
            parts.append(self.model_family_embedding(cat_indices[:, :, col]))
            col += 1
        return torch.cat(parts, dim=-1)

    def _inject_lag_predictions(self, u_t, past_preds, sample_mask=None):
        """Overwrite lag-feature positions in ``u_t`` with model predictions.

        Args:
            u_t: [batch, exogenous_size] — will be modified **in-place**.
            past_preds: list of past y-scaled predictions, most recent last.
                        Length must be >= self._max_lag.
            sample_mask: optional [batch] bool tensor. When given, only rows
                where True get the prediction; others keep u_t's existing
                value (dataframe ground truth). None = inject for every row
                (the autoregressive-inference case). Used for scheduled
                sampling during training -- see forward()'s sampling_prob.
        """
        for k, (x_idx, y_idx, lag_num, scale, offset) in enumerate(zip(
            self._lag_x_indices, self._lag_y_indices, self._lag_nums,
            self._lag_scale, self._lag_offset,
        )):
            lag = lag_num.item()
            if lag > len(past_preds):
                continue  # not enough history yet — keep dataframe value
            pred_y = past_preds[-lag][:, y_idx.item()]  # [batch]
            new_val = pred_y * scale + offset
            if sample_mask is None:
                u_t[:, x_idx.item()] = new_val
            else:
                u_t[:, x_idx.item()] = torch.where(sample_mask, new_val, u_t[:, x_idx.item()])

    def forward(self, exogenous_seq, mask=None, teacher_forcing=True, cat_indices=None,
                grud_mask=None, grud_delta=None, grud_last_obs=None, return_all_timesteps=False,
                sampling_prob=0.0, return_state=False):
        """
        Step-by-step LSTM unrolling with lag features in u_t.

        During training (teacher_forcing=True) the lag columns in
        exogenous_seq contain ground-truth shifted targets from the
        dataframe — correct for supervised learning, so (unless GRU-D is
        enabled, or sampling_prob>0 -- see below) the whole sequence can run
        through the LSTM in one batched shot instead of stepping timestep by
        timestep.

        Scheduled sampling (sampling_prob>0, only meaningful when
        teacher_forcing=True): at each step, per-sample, with probability
        sampling_prob the lag columns get the model's own prior-step
        prediction instead of the ground-truth value, same mechanism the
        autoregressive-inference path already uses. Forces the step-by-step
        path even without GRU-D, same reasoning as GRU-D forcing it: the
        per-sample injection can't happen in the single batched LSTM call.
        Exposes the model to its own errors during training instead of only
        ever seeing ground truth, targeting exposure bias in the rollout.

        During inference (teacher_forcing=False) the lag columns are
        overwritten with the model's own predictions (converted from
        y-scaled to X-scaled space via precomputed affine coefficients).

        When self.use_grud_missingness, u_t's GRU-D-eligible columns are
        replaced each step with a decayed value (toward the scaled mean, i.e.
        0) instead of the train-median-imputed value, and the hidden/cell
        state is decayed before the LSTM step -- see GRU-D (Che et al. 2018).
        Because this decay must run every timestep, GRU-D forces the
        step-by-step path even during teacher-forced training.

        Args:
            exogenous_seq: Continuous features [batch_size, seq_len, exogenous_size]
            mask: Optional mask for variable-length sequences
            teacher_forcing: If True, use ground-truth lag values; if False, autoregressive
            cat_indices: Categorical indices [batch_size, seq_len, num_cat_features]
            grud_mask/grud_delta/grud_last_obs: [batch_size, seq_len, grud_feature_dim], only
                used when self.use_grud_missingness.
            return_all_timesteps: If True, return every in-window step's prediction
                ([batch_size, seq_len, output_size]) instead of just the last one.
                Only meaningful on the step-by-step path (teacher_forcing=False with
                lag features and/or GRU-D) -- that's what makes a genuine multi-year
                autoregressive rollout usable from a single forward() call: feed a
                whole (Model, Scenario, Region) group's real Year-ordered history as
                one sequence and read off every year's prediction, each one having
                been produced from the model's own prior-step predictions rather
                than ground truth. See experiments/inference_for_one_region.py's
                _infer_lstm for the caller.
            return_state: If True, additionally return a dict with the base window's
                final (hidden, cell) LSTM state and its past_preds ring buffer, as
                (result, state). Used by training_step() to seed
                _rollout_extension() for the decoupled smoothness-penalty rollout --
                lets that continue past the base window without recomputing it.
                Only meaningful on the step-by-step path (same constraint as
                return_all_timesteps).
        """
        batch_size, seq_len, _ = exogenous_seq.size()

        # Compute embeddings and concatenate with continuous features
        emb = self._embed_categoricals(cat_indices)
        if emb is not None:
            exogenous_seq = torch.cat([exogenous_seq, emb], dim=-1)

        use_grud = (
            self.use_grud_missingness
            and grud_mask is not None and grud_delta is not None and grud_last_obs is not None
        )
        # Scheduled sampling needs a per-sample injection decision at each step,
        # which the single batched LSTM call below can't do -- forces the
        # step-by-step path, same reasoning as GRU-D.
        use_scheduled_sampling = self.has_lag_features and teacher_forcing and sampling_prob > 0
        fast_path_eligible = (
            not use_grud and not use_scheduled_sampling and (not self.has_lag_features or teacher_forcing)
        )

        if return_all_timesteps and fast_path_eligible:
            raise ValueError(
                "return_all_timesteps=True requires the step-by-step path (teacher_forcing=False "
                "with lag features and/or GRU-D enabled) -- the fast batched path only ever "
                "produces one prediction per sequence."
            )
        if return_state and fast_path_eligible:
            raise ValueError(
                "return_state=True requires the step-by-step path (GRU-D and/or scheduled "
                "sampling enabled) -- the fast batched path never builds a past_preds ring buffer."
            )

        if fast_path_eligible:
            # Fast batched path: either no lag features at all, or the lag
            # columns already hold correct ground-truth values (teacher
            # forcing) -- no need to step through timesteps one at a time.
            x = exogenous_seq
            if mask is not None:
                x = x * mask.unsqueeze(-1).expand_as(x)

            lstm_out, (hidden, cell) = self.lstm(x)

            if mask is not None:
                valid_lengths = mask.sum(dim=1).long() - 1
                batch_indices = torch.arange(batch_size, device=x.device)
                last_output = lstm_out[batch_indices, valid_lengths]
            else:
                last_output = lstm_out[:, -1, :]

            if getattr(self, "target_offset", 0) and self.target_offset > 0:
                v_t = x[:, -1, :].unsqueeze(1)
                lstm_out2, _ = self.lstm(v_t, (hidden, cell))
                return self.dense(lstm_out2[:, 0, :])
            return self.dense(last_output)

        # --- Step-by-step path: needed for autoregressive lag injection
        # and/or GRU-D per-timestep input/hidden decay. ---
        hidden = None
        cell = None
        predictions = []
        past_preds = []  # ring buffer of y-scaled predictions for lag injection
        smoothed_pred = None  # running EMA state, only used when lag_feedback_alpha is set

        for t in range(seq_len):
            u_t = exogenous_seq[:, t, :].clone()  # clone so we can modify

            # Overwrite lag positions with model's own past predictions.
            # Autoregressive inference: every sample. Scheduled sampling
            # during training: a random per-sample subset (rest keep the
            # dataframe's ground-truth lag values, standard teacher forcing).
            if self.has_lag_features and not teacher_forcing and past_preds:
                self._inject_lag_predictions(u_t, past_preds)
            elif use_scheduled_sampling and past_preds:
                sample_mask = torch.rand(batch_size, device=u_t.device) < sampling_prob
                self._inject_lag_predictions(u_t, past_preds, sample_mask=sample_mask)

            if use_grud:
                delta_t = grud_delta[:, t, :]      # [batch_size, grud_feature_dim]
                mask_t = grud_mask[:, t, :]
                last_obs_t = grud_last_obs[:, t, :]

                # Input decay: x_hat = m * x_observed + (1-m) * gamma_x * x_last_obs
                # (the GRU-D "+ (1-gamma_x) * mean" term vanishes since the
                # scaled empirical mean is 0).
                gamma_x_t = torch.exp(-F.relu(self.grud_gamma_x_weight * delta_t + self.grud_gamma_x_bias))
                u_t_grud_current = u_t.index_select(1, self.grud_feature_indices)
                x_hat_t = mask_t * u_t_grud_current + (1 - mask_t) * gamma_x_t * last_obs_t
                u_t = u_t.index_copy(1, self.grud_feature_indices, x_hat_t)

                # Hidden/cell state decay before this step's LSTM update.
                if hidden is not None:
                    gamma_h_t = torch.exp(-F.relu(self.grud_gamma_h(delta_t)))  # [batch_size, hidden_size]
                    hidden = gamma_h_t.unsqueeze(0) * hidden
                    cell = gamma_h_t.unsqueeze(0) * cell

            v_t = u_t.unsqueeze(1)  # [batch, 1, input_size]

            if mask is not None and not mask[:, t].all():
                current_pred = past_preds[-1] if past_preds else torch.zeros(
                    batch_size, self.output_size, device=u_t.device, dtype=u_t.dtype
                )
            else:
                lstm_out, (hidden, cell) = self.lstm(v_t, (hidden, cell) if hidden is not None else None)
                current_pred = self.dense(lstm_out[:, 0, :])

            predictions.append(current_pred)
            if self.lag_feedback_alpha is not None:
                raw = current_pred.detach()
                smoothed_pred = raw if smoothed_pred is None else (
                    self.lag_feedback_alpha * raw + (1 - self.lag_feedback_alpha) * smoothed_pred
                )
                past_preds.append(smoothed_pred)
            else:
                past_preds.append(current_pred.detach())

        # Base window's final state, captured here (before any optional forecast
        # step below) so training_step() can hand it to _rollout_extension() to
        # continue the rollout past the base window for the smoothness penalty,
        # without recomputing these steps.
        state = {"hidden": hidden, "cell": cell, "past_preds": list(past_preds)} if return_state else None

        if return_all_timesteps:
            result = torch.stack(predictions, dim=1)  # [batch_size, seq_len, output_size]
        elif getattr(self, "target_offset", 0) and self.target_offset > 0:
            # Optional forecast step
            u_forecast = exogenous_seq[:, -1, :].clone()
            if self.has_lag_features and not teacher_forcing and past_preds:
                self._inject_lag_predictions(u_forecast, past_preds)
            v_t = u_forecast.unsqueeze(1)
            lstm_out2, _ = self.lstm(v_t, (hidden, cell) if hidden is not None else None)
            result = self.dense(lstm_out2[:, 0, :])
        else:
            result = predictions[-1]

        return (result, state) if return_state else result

    def _rollout_extension(self, hidden, cell, past_preds, lookahead_x, lookahead_cat=None,
                            lookahead_grud_mask=None, lookahead_grud_delta=None,
                            lookahead_grud_last_obs=None):
        """Continue the autoregressive rollout past the base training window, purely to
        compute the smoothness penalty (see training_step()) over a horizon decoupled from
        sequence_length -- always self-feeds predictions into lag positions (like inference
        or unconditional scheduled sampling), never teacher-forced, and does not affect the
        primary supervised loss. This is what lets the base window stay at the accuracy-
        optimal sequence_length (e.g. 2, matching lstm_09) while still penalizing
        oscillation over a longer horizon closer to the real ~17-step inference rollout
        (see the lstm_11/12/13 experiments this was built to fix -- bumping
        sequence_length itself to get room for the penalty cost real accuracy).

        Args:
            hidden, cell: LSTM state from forward(..., return_state=True)'s base window.
            past_preds: that same call's past_preds ring buffer (list, mutated in place).
            lookahead_x/lookahead_cat/lookahead_grud_*: [batch, K, ...] real future
                features from the same group, immediately following the base window
                (see LSTMDataset's smoothness_rollout_steps). Zero-padded past each
                sample's group boundary -- caller must mask with lookahead_valid before
                using the returned predictions (padded steps are meaningless, not zero).

        Returns:
            [batch, K, output_size] y-scaled predictions, one per lookahead step.
        """
        batch_size, K, _ = lookahead_x.size()
        use_grud = (
            self.use_grud_missingness
            and lookahead_grud_mask is not None and lookahead_grud_delta is not None
            and lookahead_grud_last_obs is not None
        )
        emb = self._embed_categoricals(lookahead_cat) if lookahead_cat is not None else None

        predictions = []
        for t in range(K):
            u_t = lookahead_x[:, t, :].clone()
            if emb is not None:
                u_t = torch.cat([u_t, emb[:, t, :]], dim=-1)

            if self.has_lag_features and past_preds:
                self._inject_lag_predictions(u_t, past_preds)

            if use_grud:
                delta_t = lookahead_grud_delta[:, t, :]
                mask_t = lookahead_grud_mask[:, t, :]
                last_obs_t = lookahead_grud_last_obs[:, t, :]
                gamma_x_t = torch.exp(-F.relu(self.grud_gamma_x_weight * delta_t + self.grud_gamma_x_bias))
                u_t_grud_current = u_t.index_select(1, self.grud_feature_indices)
                x_hat_t = mask_t * u_t_grud_current + (1 - mask_t) * gamma_x_t * last_obs_t
                u_t = u_t.index_copy(1, self.grud_feature_indices, x_hat_t)

                gamma_h_t = torch.exp(-F.relu(self.grud_gamma_h(delta_t)))
                hidden = gamma_h_t.unsqueeze(0) * hidden
                cell = gamma_h_t.unsqueeze(0) * cell

            v_t = u_t.unsqueeze(1)
            lstm_out, (hidden, cell) = self.lstm(v_t, (hidden, cell))
            current_pred = self.dense(lstm_out[:, 0, :])
            predictions.append(current_pred)
            past_preds.append(current_pred.detach())  # same detach convention as forward()

        return torch.stack(predictions, dim=1)  # [batch, K, output_size]

    @staticmethod
    def _masked_mse(y_hat, y, target_obs):
        """MSE masked to originally-observed target elements only."""
        sq_err = (y_hat - y) ** 2
        return (sq_err * target_obs).sum() / target_obs.sum().clamp(min=1)

    def _scheduled_sampling_prob(self) -> float:
        """Current per-sample sampling probability, linearly ramped by epoch."""
        if not self.use_scheduled_sampling:
            return 0.0
        progress = min(1.0, self.current_epoch / max(1, self.scheduled_sampling_ramp_epochs))
        return progress * self.scheduled_sampling_max_prob

    def training_step(self, batch, batch_idx):
        x, y, mask = batch['x'], batch['y'], batch['mask']
        cat = batch.get('cat', None)
        target_obs = batch.get('target_obs', None)
        grud_kwargs = self._grud_kwargs(batch)
        sampling_prob = self._scheduled_sampling_prob()
        if self.use_scheduled_sampling:
            self.log('scheduled_sampling_prob', sampling_prob, prog_bar=False, sync_dist=True)

        # Decoupled rollout extension (preferred when the dataset built lookahead
        # tensors, i.e. LSTMTrainerConfig.smoothness_rollout_steps > 0): continues
        # the rollout past the base window using real future exogenous features,
        # so the base window itself doesn't need to grow just to fit a penalty.
        # Any of the three lookahead-based loss terms (smoothness_weight,
        # spectral_weight, extension_supervised_weight) can request this path.
        # Falls back to the older same-window curvature penalty (needs
        # sequence_length>=3) when no lookahead tensors are present, e.g.
        # older configs/checkpoints that only set smoothness_weight.
        wants_lookahead = self.smoothness_weight > 0 or self.spectral_weight > 0 or self.extension_supervised_weight > 0
        has_lookahead = wants_lookahead and 'lookahead_x' in batch
        want_all_steps = self.smoothness_weight > 0 and not has_lookahead and x.size(1) >= 3

        if has_lookahead:
            y_hat, state = self(x, mask, teacher_forcing=True, cat_indices=cat, sampling_prob=sampling_prob,
                                 return_state=True, **grud_kwargs)
        else:
            y_hat_all = self(x, mask, teacher_forcing=True, cat_indices=cat, sampling_prob=sampling_prob,
                              return_all_timesteps=want_all_steps, **grud_kwargs)
            y_hat = y_hat_all[:, -1, :] if want_all_steps else y_hat_all

        if target_obs is not None:
            loss = self._masked_mse(y_hat, y, target_obs)
        else:
            loss = F.mse_loss(y_hat, y)
        self.log('train_loss', loss, prog_bar=True, sync_dist=True)

        if has_lookahead:
            ext_preds = self._rollout_extension(
                state["hidden"], state["cell"], state["past_preds"],
                batch["lookahead_x"], lookahead_cat=batch.get("lookahead_cat"),
                lookahead_grud_mask=batch.get("lookahead_grud_mask"),
                lookahead_grud_delta=batch.get("lookahead_grud_delta"),
                lookahead_grud_last_obs=batch.get("lookahead_grud_last_obs"),
            )  # [batch, K, output_size]
            valid = batch["lookahead_valid"]  # [batch, K], 1.0 = real row, 0.0 = padding

            if self.smoothness_weight > 0:
                # Older unsupervised curvature penalty (kept for backward
                # compatibility / reproducing lstm_11-14) -- bridges in the base
                # window's own last prediction so the penalty also covers the
                # boundary, not just the extension's interior.
                full_traj = torch.cat([y_hat.unsqueeze(1), ext_preds], dim=1)  # [batch, K+1, output]
                full_valid = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)  # [batch, K+1]
                second_diff = full_traj[:, 2:, :] - 2 * full_traj[:, 1:-1, :] + full_traj[:, :-2, :]
                term_valid = (full_valid[:, :-2] * full_valid[:, 1:-1] * full_valid[:, 2:]).unsqueeze(-1)
                term_valid = term_valid.expand_as(second_diff)
                smoothness_penalty = (second_diff ** 2 * term_valid).sum() / term_valid.sum().clamp(min=1)
                self.log('train_smoothness_penalty', smoothness_penalty, prog_bar=False, sync_dist=True)
                loss = loss + self.smoothness_weight * smoothness_penalty

            if self.extension_supervised_weight > 0:
                # Real ground-truth MSE at each lookahead step -- rewards
                # accuracy over a self-fed horizon directly, unlike the
                # unsupervised penalties above, which lstm_14 showed can teach
                # the model to collapse toward a flat trajectory during
                # self-feeding instead of tracking real dynamics (no real
                # target ever corrects it there). Masked by both step validity
                # (padding near a group's end) and per-target observedness.
                lookahead_y = batch["lookahead_y"]
                obs = batch["lookahead_target_obs"] * valid.unsqueeze(-1)
                sq_err = (ext_preds - lookahead_y) ** 2
                extension_loss = (sq_err * obs).sum() / obs.sum().clamp(min=1)
                self.log('train_extension_supervised_loss', extension_loss, prog_bar=False, sync_dist=True)
                loss = loss + self.extension_supervised_weight * extension_loss

            if self.spectral_weight > 0:
                # Nyquist-frequency (period-2 alternation) share of the
                # extension rollout's spectral energy -- unlike the raw
                # curvature penalty above, this leaves real low/mid-frequency
                # trend content (including genuine peaks/declines) untouched,
                # targeting specifically the sawtooth frequency. A diagnostic
                # (experiments/diagnose_spectral_content.py) found the sawtooth's
                # apparent prevalence by sign-flip-rate is misleading for some
                # targets (e.g. CO2: high sign-flip rate but low actual energy
                # at the alternation frequency) -- the likely reason a blanket
                # curvature penalty cost so much real accuracy in lstm_11-14.
                # Only computed on samples with a full K-step valid lookahead
                # (needed for a clean, evenly-sampled FFT window); padded/
                # partial samples are skipped for this term only (still
                # contribute to the supervised loss above via per-step masking).
                fully_valid = valid.all(dim=1)  # [batch]
                if fully_valid.any():
                    seg = ext_preds[fully_valid]  # [n_valid, K, output_size]
                    seg = seg - seg.mean(dim=1, keepdim=True)
                    fft = torch.fft.rfft(seg, dim=1)
                    power = (fft.real ** 2 + fft.imag ** 2)[:, 1:, :]  # drop DC bin
                    nyquist_power = power[:, -1, :]
                    total_power = power.sum(dim=1) + 1e-8
                    spectral_penalty = (nyquist_power / total_power).mean()
                    self.log('train_spectral_penalty', spectral_penalty, prog_bar=False, sync_dist=True)
                    loss = loss + self.spectral_weight * spectral_penalty
        elif want_all_steps:
            # Second difference across the model's own consecutive self-fed
            # predictions: pred[t+1] - 2*pred[t] + pred[t-1]. Zero for a
            # perfectly linear (or constant) trajectory; large for period-2
            # alternation. Computed on raw model output (y-scaled), unmasked --
            # this is a regularizer on the model's own dynamics, not a
            # ground-truth-fit term, so target_obs (which only applies to the
            # final step) doesn't apply here.
            second_diff = y_hat_all[:, 2:, :] - 2 * y_hat_all[:, 1:-1, :] + y_hat_all[:, :-2, :]
            smoothness_penalty = (second_diff ** 2).mean()
            self.log('train_smoothness_penalty', smoothness_penalty, prog_bar=False, sync_dist=True)
            loss = loss + self.smoothness_weight * smoothness_penalty

        return loss

    def validation_step(self, batch, batch_idx):
        x, y, mask = batch['x'], batch['y'], batch['mask']
        cat = batch.get('cat', None)
        target_obs = batch.get('target_obs', None)

        y_hat = self(x, mask, teacher_forcing=False, cat_indices=cat, **self._grud_kwargs(batch))
        if target_obs is not None:
            loss = self._masked_mse(y_hat, y, target_obs)
        else:
            loss = F.mse_loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True, sync_dist=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y, mask = batch['x'], batch['y'], batch['mask']
        cat = batch.get('cat', None)
        target_obs = batch.get('target_obs', None)

        y_hat = self(x, mask, teacher_forcing=False, cat_indices=cat, **self._grud_kwargs(batch))
        if target_obs is not None:
            loss = self._masked_mse(y_hat, y, target_obs)
        else:
            loss = F.mse_loss(y_hat, y)
        self.log('test_loss', loss, sync_dist=True)
        return y_hat

    def predict_step(self, batch, batch_idx):
        x, mask = batch['x'], batch['mask']
        cat = batch.get('cat', None)

        return self(x, mask, teacher_forcing=False, cat_indices=cat, **self._grud_kwargs(batch))

    def _grud_kwargs(self, batch: Dict) -> Dict:
        """Pull GRU-D tensors out of a batch dict, if this model uses them."""
        if not self.use_grud_missingness:
            return {}
        return {
            "grud_mask": batch.get("grud_mask"),
            "grud_delta": batch.get("grud_delta"),
            "grud_last_obs": batch.get("grud_last_obs"),
        }

    def configure_optimizers(self):
        if self.optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_name.lower() == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.learning_rate,
                momentum=self.scheduler_params.get("momentum", 0.9),
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

        if self.scheduler_name is None:
            return optimizer

        if self.scheduler_name.lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.scheduler_params.get("T_max", 100)
            )
        elif self.scheduler_name.lower() == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.scheduler_params.get("step_size", 30),
                gamma=self.scheduler_params.get("gamma", 0.1)
            )
        else:
            raise ValueError(f"Unsupported scheduler: {self.scheduler_name}")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            }
        }


def _find_lag_feature_indices(
    features: List[str],
    targets: List[str],
) -> Dict[int, List[int]]:
    """Map lag number -> list of feature indices for lagged-target columns.

    Naming convention from ``add_lag_features``:
      lag-1: ``prev_<target>``
      lag-k: ``prev<k>_<target>``

    Returns e.g. ``{1: [4, 5, ...], 2: [13, 14, ...]}``  (indices into
    *features*).
    """
    import re
    lag_map: Dict[int, List[int]] = {}
    for idx, col in enumerate(features):
        for t in targets:
            if col == f"prev_{t}":
                lag_map.setdefault(1, []).append(idx)
                break
            m = re.match(rf"prev(\d+)_{re.escape(t)}$", col)
            if m:
                lag_map.setdefault(int(m.group(1)), []).append(idx)
                break
    return lag_map


def create_lstm_datasets(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    features: List[str],
    targets: List[str],
    sequence_length: int = 1,
    target_offset: int = 0,
    mask_value: float = -1.0,
    categorical_features: Optional[List[str]] = None,
    use_grud_missingness: bool = False,
    smoothness_rollout_steps: int = 0,
) -> Tuple[LSTMDataset, LSTMDataset]:
    """Create LSTM datasets for training and validation with proper group handling.

    smoothness_rollout_steps: only applied to the *training* dataset (validation_step
    doesn't use the smoothness penalty) -- see LSTMDataset and LSTMModel.training_step().
    """
    categorical_features = categorical_features or []
    continuous_features = [f for f in features if f not in categorical_features]

    # Ensure all continuous feature columns are numeric and aligned between train/val
    train_data_enc, (val_data_enc,), encoded_features, _ = _one_hot_encode_and_align_features(
        train_data,
        [val_data],
        continuous_features,
    )
    # Carry categorical columns through (already int-coded upstream)
    for col in categorical_features:
        if col in train_data.columns:
            train_data_enc[col] = train_data[col].values
        if col in val_data.columns:
            val_data_enc[col] = val_data[col].values

    # Full feature list = encoded continuous + categorical
    all_features = encoded_features + categorical_features

    # Identify lag-target feature indices within the *continuous* feature list.
    # These indices correspond to positions in the scaled X tensor (categoricals
    # are handled separately via embeddings and are not part of X_cont_scaled).
    lag_indices = _find_lag_feature_indices(encoded_features, targets)
    if lag_indices:
        logging.info(
            "LSTM lag-feature indices (in continuous features): %s",
            {k: v for k, v in sorted(lag_indices.items())},
        )

    train_dataset = LSTMDataset(
        train_data_enc, all_features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        mask_value=mask_value,
        fit_scalers=True,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        lag_indices=lag_indices,
        smoothness_rollout_steps=smoothness_rollout_steps,
    )

    val_dataset = LSTMDataset(
        val_data_enc, all_features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        mask_value=mask_value,
        scaler_X=train_dataset.scaler_X,
        scaler_y=train_dataset.scaler_y,
        fit_scalers=False,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        lag_indices=lag_indices,
    )

    # Indices (within `encoded_features`) of the continuous features GRU-D
    # actually applies decay to -- needed by create_lstm_model to size gamma_x/gamma_h.
    grud_feature_indices = [encoded_features.index(f) for f in train_dataset.grud_feature_names]

    return train_dataset, val_dataset, encoded_features, grud_feature_indices


def create_lstm_dataloaders(
    train_dataset: LSTMDataset,
    val_dataset: LSTMDataset,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """Create data loaders for LSTM training.

    2026-08-16: num_workers default dropped 4->0. LSTMDataset fully
    pre-materializes every sample as in-memory tensors in __init__, so
    __getitem__ is just tensor slicing -- no I/O or CPU work per item to
    parallelize across worker processes, meaning num_workers>0 was pure
    overhead here (extra forked processes, cross-process batch collation),
    and became a real problem once the lookahead-rollout tensors
    (smoothness_rollout_steps, see LSTMDataset) roughly 4x'd the dataset's
    in-memory footprint: each worker's Python refcounting touches on that
    larger dataset triggered copy-on-write page duplication, pushing 4
    concurrent training runs to ~15.6/15.7GB RAM used. 0 = single-process,
    no forking, no duplication -- should be equal or faster here, not just
    lighter, precisely because there's nothing to parallelize.
    """

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )

    return train_loader, val_loader


def create_lstm_model(
    features: List[str],
    output_size: int,
    config: LSTMTrainerConfig,
    num_model_families: int = 0,
    num_regions: int = 0,
    grud_feature_indices: Optional[List[int]] = None,
    lag_indices: Optional[Dict[int, List[int]]] = None,
) -> LSTMModel:
    """Create LSTM model with given configuration.

    Args:
        features: Continuous (encoded) feature names — categoricals are handled via embeddings.
        grud_feature_indices: Indices (within `features`) of continuous features GRU-D should
            decay -- from create_lstm_datasets. Only used when config.use_grud_missingness.
        lag_indices: {lag_num: [feat_idx, ...]} mapping for autoregressive lag injection.
    """
    # exogenous_size = number of continuous features in the data tensor
    exogenous_size = len(features)

    return LSTMModel(
        exogenous_size=exogenous_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        output_size=output_size,
        dropout=config.dropout,
        bidirectional=config.bidirectional,
        dense_hidden_size=config.dense_hidden_size,
        dense_dropout=config.dense_dropout,
        learning_rate=config.learning_rate,
        optimizer=config.optimizer,
        weight_decay=config.weight_decay,
        scheduler=config.scheduler,
        scheduler_params=config.scheduler_params,
        mask_value=config.mask_value,
        target_offset=config.target_offset,
        num_model_families=num_model_families,
        num_regions=num_regions,
        embedding_dim=config.embedding_dim,
        use_grud_missingness=config.use_grud_missingness,
        grud_feature_indices=grud_feature_indices,
        lag_indices=lag_indices,
        use_scheduled_sampling=config.use_scheduled_sampling,
        scheduled_sampling_max_prob=config.scheduled_sampling_max_prob,
        scheduled_sampling_ramp_epochs=config.scheduled_sampling_ramp_epochs,
        smoothness_weight=config.smoothness_weight,
        spectral_weight=config.spectral_weight,
        extension_supervised_weight=config.extension_supervised_weight,
    )


def create_lstm_search_trainer(
    config: LSTMTrainerConfig,
    checkpoint_callback: ModelCheckpoint,
    log_dir: Optional[str] = None,
) -> Trainer:
    """Create trainer for LSTM hyperparameter search with multi-device support."""
    early_stop = EarlyStopping(monitor=config.monitor, patience=config.patience, mode=config.mode)

    logger = False
    if log_dir:
        logger = CSVLogger(save_dir=log_dir, name="", version="")

    return Trainer(
        max_epochs=config.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=config.devices,  # Multi-device for search to handle 8 processes per GPU
        strategy="auto",
        gradient_clip_val=config.gradient_clip_val,
        callbacks=[early_stop, checkpoint_callback],
        logger=logger,
        enable_progress_bar=False,
    )


def create_lstm_final_trainer(
    config: LSTMTrainerConfig,
    ckpt_path: str,
    log_dir: Optional[str] = None,
) -> Trainer:
    """Create trainer for final LSTM model training with early stopping on val_loss."""
    early_stop = EarlyStopping(
        monitor="val_loss", patience=config.final_patience, mode="min",
    )
    checkpoint = ModelCheckpoint(
        dirpath=os.path.dirname(ckpt_path),
        filename=os.path.splitext(os.path.basename(ckpt_path))[0],
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    progress_bar = TQDMProgressBar(refresh_rate=5000)

    logger = False
    if log_dir:
        logger = CSVLogger(save_dir=log_dir, name="", version="")

    return Trainer(
        max_epochs=config.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=config.devices,
        strategy="auto",
        gradient_clip_val=config.gradient_clip_val,
        callbacks=[early_stop, checkpoint, progress_bar],
        logger=logger,
        num_sanity_val_steps=0,  # Skip validation sanity checks
    )



def create_lstm_datasets_with_forecasting(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    features: List[str],
    targets: List[str],
    sequence_length: int = 10,
    mode: str = "train"
) -> tuple:
    """Create LSTM datasets with proper future feature handling for forecasting."""
    from configs.models.lstm import LSTMDatasetConfig

    dataset_config = LSTMDatasetConfig()
    feature_groups = dataset_config.build_feature_groups(features)

    known_future = feature_groups["time_varying_known_reals"] + feature_groups["time_varying_known_categoricals"]
    unknown_future = feature_groups["time_varying_unknown_reals"]

    if mode == "train":
        # Training: use all features as-is
        train_dataset, val_dataset, encoded_features, _ = create_lstm_datasets(
            train_data, val_data, features, targets,
            sequence_length=sequence_length,
        )
        return train_dataset, val_dataset, len(unknown_future)

    elif mode == "predict":
        # Prediction: limit future unknown features to historical values only
        # Create modified test data for proper forecasting
        predict_data = test_data.copy()

        # For unknown_future features: use only historical values (lag them forward)
        # For known_future features: use actual future values
        for col in unknown_future:
            if col in predict_data.columns:
                # Use last known value for each group (simple forward fill)
                predict_data[col] = predict_data.groupby(['Model', 'Scenario', 'Region'])[col].ffill()

        # Use a dummy split for create_lstm_datasets then take the "val" dataset
        # which uses scalers fitted on predict_data
        test_dataset, _, _, _ = create_lstm_datasets(
            predict_data, predict_data, features, targets,
            sequence_length=sequence_length,
        )
        return test_dataset, len(unknown_future)

    else:
        raise ValueError(f"Unknown mode: {mode}")


def hyperparameter_search_lstm_parallel(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    targets: List[str],
    run_id: str,
    features: List[str] = None,
    categorical_features: Optional[List[str]] = None,
    num_model_families: int = 0,
    num_regions: int = 0,
) -> Dict:
    """Perform parallel hyperparameter search for LSTM model."""
    import torch.multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import torch.distributed as dist

    categorical_features = categorical_features or []

    search_cfg = LSTMSearchSpace()
    if features is None:
        from configs.data import NON_FEATURE_COLUMNS, INDEX_COLUMNS
        exclude_columns = NON_FEATURE_COLUMNS + INDEX_COLUMNS + ['Step']
        features = [col for col in train_data.columns if col not in targets and col not in exclude_columns]

    # Generate all parameter combinations
    param_list = list(ParameterSampler(
        search_cfg.param_dist, n_iter=search_cfg.search_iter_n, random_state=0
    ))

    # Get number of available GPUs
    num_gpus = torch.cuda.device_count()
    logging.info(f"Using {num_gpus} GPUs for parallel hyperparameter search")

    # Group parameters by GPU (distribute evenly)
    param_groups = [[] for _ in range(num_gpus)]
    for i, params in enumerate(param_list):
        param_groups[i % num_gpus].append((i, params))

    # Function to train on a specific GPU
    def train_on_gpu(gpu_id, param_assignments, shared_results):
        torch.cuda.set_device(gpu_id)
        device_results = []

        for trial_id, params in param_assignments:
            logging.info(f"GPU {gpu_id} - Trial {trial_id+1}: {params}")

            try:
                # Create datasets
                sequence_length = params.get("sequence_length", LSTMTrainerConfig().sequence_length)
                train_dataset, val_dataset, model_features, _ = create_lstm_datasets(
                    train_data, val_data, features, targets, sequence_length=sequence_length, target_offset=LSTMTrainerConfig().target_offset,
                    categorical_features=categorical_features,
                )

                # Create data loaders
                batch_size = params.get("batch_size", 32)
                train_loader, val_loader = create_lstm_dataloaders(
                    train_dataset, val_dataset, batch_size=batch_size
                )

                # Create model with search parameters
                embedding_dim = params.get("embedding_dim", LSTMTrainerConfig().embedding_dim)
                config = LSTMTrainerConfig(
                    hidden_size=params.get("hidden_size", 64),
                    num_layers=params.get("num_layers", 1),
                    dropout=params.get("dropout", 0.0),
                    bidirectional=params.get("bidirectional", False),
                    dense_hidden_size=params.get("dense_hidden_size", 64),
                    dense_dropout=params.get("dense_dropout", 0.0),
                    learning_rate=params.get("learning_rate", 0.001),
                    batch_size=batch_size,
                    weight_decay=params.get("weight_decay", 0.0),
                    sequence_length=sequence_length,
                    embedding_dim=embedding_dim,
                    max_epochs=20,
                    patience=3,
                    devices=1  # Single device per process
                )

                output_size = len(targets)
                model = create_lstm_model(
                    model_features, output_size, config,
                    num_model_families=num_model_families, num_regions=num_regions,
                    lag_indices=train_dataset.lag_indices,
                )
                model.set_lag_scale_buffers(train_dataset.scaler_X, train_dataset.scaler_y)

                # Create trainer for single GPU
                search_checkpoint = ModelCheckpoint(
                    dirpath=os.path.join(get_run_root(run_id), "search", f"trial_{trial_id}"),
                    filename="best",
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1
                )

                trial_log_dir = os.path.join(get_run_root(run_id), "search", f"trial_{trial_id}", "logs")
                trainer = Trainer(
                    max_epochs=config.max_epochs,
                    accelerator="gpu",
                    devices=[gpu_id],  # Specific GPU
                    strategy="auto",
                    gradient_clip_val=config.gradient_clip_val,
                    callbacks=[EarlyStopping(monitor="val_loss", patience=config.patience, mode="min"), search_checkpoint],
                    logger=CSVLogger(save_dir=trial_log_dir, name="", version=""),
                    enable_progress_bar=False,
                )

                # Train
                trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

                # Get validation loss
                val_loss = trainer.callback_metrics["val_loss"].item()
                result = {**params, "val_loss": val_loss, "trial_id": trial_id}
                device_results.append(result)

                logging.info(f"GPU {gpu_id} - Trial {trial_id+1} completed with val_loss: {val_loss:.4f}")

            except Exception as e:
                logging.error(f"GPU {gpu_id} - Trial {trial_id+1} failed: {str(e)}")
                device_results.append({**params, "val_loss": float("inf"), "trial_id": trial_id, "error": str(e)})

        shared_results.extend(device_results)

    # Run parallel training
    with mp.Manager() as manager:
        shared_results = manager.list()
        processes = []

        for gpu_id in range(num_gpus):
            if param_groups[gpu_id]:  # Only start process if there are parameters to train
                p = mp.Process(target=train_on_gpu, args=(gpu_id, param_groups[gpu_id], shared_results))
                p.start()
                processes.append(p)

        # Wait for all processes to complete
        for p in processes:
            p.join()

        # Convert to regular list
        search_results = list(shared_results)

    # Find best parameters
    valid_results = [r for r in search_results if r["val_loss"] != float("inf")]
    if not valid_results:
        raise RuntimeError("All hyperparameter trials failed")

    best_result = min(valid_results, key=lambda x: x["val_loss"])
    best_params = {k: v for k, v in best_result.items() if k not in ["val_loss", "trial_id", "error"]}
    best_score = best_result["val_loss"]

    # Save search results
    search_results_df = pd.DataFrame(search_results)
    search_results_path = os.path.join(get_run_root(run_id), "search_results.csv")
    os.makedirs(os.path.dirname(search_results_path), exist_ok=True)
    search_results_df.to_csv(search_results_path, index=False)
    logging.info(f"Search results saved to: {search_results_path}")

    # Log best params per sequence_length and save a CSV report
    if "sequence_length" in search_results_df.columns:
        finite_df = search_results_df[np.isfinite(search_results_df["val_loss"])].copy()
        if not finite_df.empty:
            idx = finite_df.groupby("sequence_length")["val_loss"].idxmin()
            best_by_seq = finite_df.loc[idx].sort_values("sequence_length")
            best_by_seq_path = os.path.join(get_run_root(run_id), "search_best_by_seq_len.csv")
            best_by_seq.to_csv(best_by_seq_path, index=False)
            logging.info("Best params per sequence_length:")
            for _, row in best_by_seq.iterrows():
                seq = int(row["sequence_length"]) if not pd.isna(row["sequence_length"]) else None
                score = float(row["val_loss"]) if not pd.isna(row["val_loss"]) else None
                params_str = ", ".join(
                    f"{k}={row[k]}" for k in search_results_df.columns
                    if k not in ("val_loss", "trial_id", "error") and k in row and not pd.isna(row[k])
                )
                logging.info(f"  seq_len={seq}: val_loss={score:.4f} | {params_str}")

    logging.info(f"Best LSTM Params: {best_params} with Val Loss: {best_score:.4f}")
    return best_params


def hyperparameter_search_lstm(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    targets: List[str],
    run_id: str,
    features: List[str] = None,
    categorical_features: Optional[List[str]] = None,
    num_model_families: int = 0,
    num_regions: int = 0,
) -> Dict:
    """Perform hyperparameter search for LSTM model (wrapper function)."""
    # Use parallel search if multiple GPUs available, otherwise sequential
    if torch.cuda.device_count() > 1:
        logging.info(f"Using parallel hyperparameter search with {torch.cuda.device_count()} GPUs")
        return hyperparameter_search_lstm_parallel(
            train_data, val_data, targets, run_id, features,
            categorical_features=categorical_features,
            num_model_families=num_model_families, num_regions=num_regions,
        )
    else:
        logging.info("Using sequential hyperparameter search (single GPU)")
        return hyperparameter_search_lstm_sequential(
            train_data, val_data, targets, run_id, features,
            categorical_features=categorical_features,
            num_model_families=num_model_families, num_regions=num_regions,
        )


def hyperparameter_search_lstm_sequential(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    targets: List[str],
    run_id: str,
    features: List[str] = None,
    categorical_features: Optional[List[str]] = None,
    num_model_families: int = 0,
    num_regions: int = 0,
) -> Dict:
    """Sequential hyperparameter search (original implementation)."""
    categorical_features = categorical_features or []

    search_cfg = LSTMSearchSpace()
    # Use features from preprocessing if provided, otherwise derive from columns (but this shouldn't happen)
    if features is None:
        from configs.data import NON_FEATURE_COLUMNS, INDEX_COLUMNS
        exclude_columns = NON_FEATURE_COLUMNS + INDEX_COLUMNS + ['Step']  # Step is added by sequence preprocessing
        features = [col for col in train_data.columns if col not in targets and col not in exclude_columns]

    search_results = []
    best_score = float("inf")
    best_params = None

    for i, params in enumerate(ParameterSampler(
        search_cfg.param_dist, n_iter=search_cfg.search_iter_n, random_state=0
    )):
        logging.info(f"LSTM Search Iteration {i+1}/{search_cfg.search_iter_n} - Params: {params}")

        # Create datasets
        sequence_length = params.get("sequence_length", LSTMTrainerConfig().sequence_length)
        train_dataset, val_dataset, model_features, _ = create_lstm_datasets(
            train_data, val_data, features, targets, sequence_length=sequence_length, target_offset=LSTMTrainerConfig().target_offset,
            categorical_features=categorical_features,
        )

        # Create data loaders
        batch_size = params.get("batch_size", 32)
        train_loader, val_loader = create_lstm_dataloaders(
            train_dataset, val_dataset, batch_size=batch_size
        )

        # Create model with search parameters
        embedding_dim = params.get("embedding_dim", LSTMTrainerConfig().embedding_dim)
        config = LSTMTrainerConfig(
            hidden_size=params.get("hidden_size", 64),
            num_layers=params.get("num_layers", 1),
            dropout=params.get("dropout", 0.0),
            bidirectional=params.get("bidirectional", False),
            dense_hidden_size=params.get("dense_hidden_size", 64),
            dense_dropout=params.get("dense_dropout", 0.0),
            learning_rate=params.get("learning_rate", 0.001),
            batch_size=batch_size,
            weight_decay=params.get("weight_decay", 0.0),
            sequence_length=sequence_length,
            embedding_dim=embedding_dim,
            max_epochs=20,  # Reduced for search
            patience=3,  # Reduced for search
            devices=1  # Use single device for sequential search
        )

        output_size = len(targets)

        model = create_lstm_model(
            model_features, output_size, config,
            num_model_families=num_model_families, num_regions=num_regions,
            lag_indices=train_dataset.lag_indices,
        )
        model.set_lag_scale_buffers(train_dataset.scaler_X, train_dataset.scaler_y)

        # Create trainer for search
        trial_dir = os.path.join(get_run_root(run_id), "search", f"trial_{i}")
        search_checkpoint = ModelCheckpoint(
            dirpath=trial_dir,
            filename="best",
            monitor="val_loss",
            mode="min",
            save_top_k=1
        )

        trial_log_dir = os.path.join(trial_dir, "logs")
        trainer = create_lstm_search_trainer(config, search_checkpoint, log_dir=trial_log_dir)

        # Train
        trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

        # Get validation loss
        val_loss = trainer.callback_metrics["val_loss"].item()
        search_results.append({**params, "val_loss": val_loss})

        if val_loss < best_score:
            best_score = val_loss
            best_params = params

        logging.info(f"Trial {i+1} Val Loss: {val_loss:.4f}")

    # Save search results like TFT
    search_results_df = pd.DataFrame(search_results)
    search_results_path = os.path.join(get_run_root(run_id), "search_results.csv")
    os.makedirs(os.path.dirname(search_results_path), exist_ok=True)
    search_results_df.to_csv(search_results_path, index=False)
    logging.info(f"Search results saved to: {search_results_path}")

    # Log best params per sequence_length and save a CSV report
    if "sequence_length" in search_results_df.columns:
        finite_df = search_results_df[np.isfinite(search_results_df["val_loss"])].copy()
        if not finite_df.empty:
            idx = finite_df.groupby("sequence_length")["val_loss"].idxmin()
            best_by_seq = finite_df.loc[idx].sort_values("sequence_length")
            best_by_seq_path = os.path.join(get_run_root(run_id), "search_best_by_seq_len.csv")
            best_by_seq.to_csv(best_by_seq_path, index=False)
            logging.info("Best params per sequence_length:")
            for _, row in best_by_seq.iterrows():
                seq = int(row["sequence_length"]) if not pd.isna(row["sequence_length"]) else None
                score = float(row["val_loss"]) if not pd.isna(row["val_loss"]) else None
                params_str = ", ".join(
                    f"{k}={row[k]}" for k in search_results_df.columns
                    if k not in ("val_loss", "trial_id", "error") and k in row and not pd.isna(row[k])
                )
                logging.info(f"  seq_len={seq}: val_loss={score:.4f} | {params_str}")

    logging.info(f"Best LSTM Params: {best_params} with Val Loss: {best_score:.4f}")
    return best_params


def _is_primary_rank() -> bool:
    """Check if this is the primary DDP rank (or non-DDP)."""
    rank_vars = [
        os.getenv("LOCAL_RANK"),
        os.getenv("PL_TRAINER_GLOBAL_RANK"),
        os.getenv("GLOBAL_RANK"),
        os.getenv("RANK"),
    ]
    return all(rv in (None, "0") for rv in rank_vars)


def _split_by_groups(
    df: pd.DataFrame,
    group_cols: List[str],
    monitor_frac: float = 0.1,
    seed: int = 0,
) -> tuple:
    """Split a DataFrame by group IDs into train and monitor portions.

    Returns (train_df, monitor_df) where monitor_df contains ~monitor_frac
    of the unique groups (all their rows) and train_df contains the rest.
    """
    groups = df[group_cols].drop_duplicates()
    monitor_groups = groups.sample(frac=monitor_frac, random_state=seed)
    monitor_keys = set(map(tuple, monitor_groups.itertuples(index=False, name=None)))
    is_monitor = df[group_cols].apply(lambda r: tuple(r) in monitor_keys, axis=1)
    return df[~is_monitor].reset_index(drop=True), df[is_monitor].reset_index(drop=True)


def train_final_lstm(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    targets: List[str],
    run_id: str,
    best_params: Dict,
    session_state: Optional[Dict] = None,
    features: List[str] = None,
    categorical_features: Optional[List[str]] = None,
    num_model_families: int = 0,
    num_regions: int = 0,
) -> None:
    """Train final LSTM model on combined train+val data with early stopping.

    Combines train and val data to maximise training signal, then holds out
    ~10% of groups as a monitoring-only validation set for early stopping.
    Per-epoch metrics are logged via CSVLogger.

    Under DDP, only rank 0 logs metrics and saves artifacts to session_state.
    All ranks build the dataset and model (cheap) so trainer.fit() can proceed.
    """
    from configs.data import INDEX_COLUMNS

    primary = _is_primary_rank()
    categorical_features = categorical_features or []

    if features is None:
        from configs.data import NON_FEATURE_COLUMNS
        exclude_columns = NON_FEATURE_COLUMNS + INDEX_COLUMNS + ['Step']
        features = [col for col in train_data.columns if col not in targets and col not in exclude_columns]

    # Combine train+val, then re-split: ~90% for training, ~10% for monitoring
    combined_data = pd.concat([train_data, val_data], ignore_index=True)
    combined_train, monitor_data = _split_by_groups(combined_data, INDEX_COLUMNS)

    sequence_length = best_params.get("sequence_length", LSTMTrainerConfig().sequence_length)
    target_offset = best_params.get("target_offset", LSTMTrainerConfig().target_offset)

    use_grud_missingness = best_params.get("use_grud_missingness", LSTMTrainerConfig().use_grud_missingness)
    use_scheduled_sampling = best_params.get("use_scheduled_sampling", LSTMTrainerConfig().use_scheduled_sampling)
    scheduled_sampling_max_prob = best_params.get(
        "scheduled_sampling_max_prob", LSTMTrainerConfig().scheduled_sampling_max_prob
    )
    scheduled_sampling_ramp_epochs = best_params.get(
        "scheduled_sampling_ramp_epochs", LSTMTrainerConfig().scheduled_sampling_ramp_epochs
    )
    smoothness_weight = best_params.get("smoothness_weight", LSTMTrainerConfig().smoothness_weight)
    spectral_weight = best_params.get("spectral_weight", LSTMTrainerConfig().spectral_weight)
    extension_supervised_weight = best_params.get(
        "extension_supervised_weight", LSTMTrainerConfig().extension_supervised_weight
    )
    smoothness_rollout_steps = best_params.get(
        "smoothness_rollout_steps", LSTMTrainerConfig().smoothness_rollout_steps
    )
    _wants_lookahead = smoothness_weight > 0 or spectral_weight > 0 or extension_supervised_weight > 0

    # Create datasets: scalers fit on combined_train, applied to monitor
    train_dataset, monitor_dataset, encoded_features, grud_feature_indices = create_lstm_datasets(
        combined_train, monitor_data, features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        smoothness_rollout_steps=smoothness_rollout_steps if _wants_lookahead else 0,
    )
    non_numeric_cols = _infer_non_numeric_feature_columns(combined_train, [f for f in features if f not in categorical_features])

    batch_size = best_params.get("batch_size", 32)
    train_loader, val_loader = create_lstm_dataloaders(
        train_dataset, monitor_dataset, batch_size=batch_size,
    )

    # Create final model
    embedding_dim = best_params.get("embedding_dim", LSTMTrainerConfig().embedding_dim)
    config = LSTMTrainerConfig(
        hidden_size=best_params.get("hidden_size", 64),
        num_layers=best_params.get("num_layers", 1),
        dropout=best_params.get("dropout", 0.0),
        bidirectional=best_params.get("bidirectional", False),
        dense_hidden_size=best_params.get("dense_hidden_size", 64),
        dense_dropout=best_params.get("dense_dropout", 0.0),
        learning_rate=best_params.get("learning_rate", 0.001),
        batch_size=batch_size,
        weight_decay=best_params.get("weight_decay", 0.0),
        sequence_length=sequence_length,
        target_offset=target_offset,
        embedding_dim=embedding_dim,
        use_grud_missingness=use_grud_missingness,
        use_scheduled_sampling=use_scheduled_sampling,
        scheduled_sampling_max_prob=scheduled_sampling_max_prob,
        scheduled_sampling_ramp_epochs=scheduled_sampling_ramp_epochs,
        smoothness_weight=smoothness_weight,
        spectral_weight=spectral_weight,
        extension_supervised_weight=extension_supervised_weight,
    )

    output_size = len(targets)

    model = create_lstm_model(
        encoded_features, output_size, config,
        num_model_families=num_model_families,
        num_regions=num_regions,
        grud_feature_indices=grud_feature_indices,
        lag_indices=train_dataset.lag_indices,
    )
    model.set_lag_scale_buffers(train_dataset.scaler_X, train_dataset.scaler_y)

    # Create final trainer with early stopping and CSV logging
    final_dir = os.path.join(get_run_root(run_id), "final")
    os.makedirs(final_dir, exist_ok=True)

    final_ckpt_path = os.path.join(final_dir, "best.ckpt")
    log_dir = os.path.join(final_dir, "logs")
    trainer = create_lstm_final_trainer(config, ckpt_path=final_ckpt_path, log_dir=log_dir)

    if primary:
        logging.info(
            "LSTM final training: combined=%d (train=%d monitor=%d), "
            "up to %d epochs with early stopping (patience=%d)",
            len(combined_data), len(train_dataset), len(monitor_dataset),
            config.max_epochs, config.final_patience,
        )

    # Train with validation for early stopping
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if primary:
        train_loss = trainer.callback_metrics.get("train_loss")
        val_loss = trainer.callback_metrics.get("val_loss")
        stopped_epoch = trainer.current_epoch
        if train_loss is not None:
            logging.info(
                "LSTM final training done -> train_loss=%.4f val_loss=%s stopped_epoch=%d",
                train_loss,
                f"{val_loss:.4f}" if val_loss is not None else "NA",
                stopped_epoch,
            )
        else:
            logging.warning("Final training loss not available in callback metrics")

    # ModelCheckpoint already saved the best weights to final_ckpt_path.
    # Save scalers and config to session state (only on primary rank)
    if primary and session_state is not None:
        session_state["lstm_scaler_X"] = train_dataset.scaler_X
        session_state["lstm_scaler_y"] = train_dataset.scaler_y
        session_state["lstm_config"] = config
        session_state["lstm_raw_features"] = features
        session_state["lstm_features"] = encoded_features
        session_state["lstm_non_numeric_features"] = non_numeric_cols
        session_state["lstm_categorical_features"] = categorical_features
        session_state["lstm_num_model_families"] = num_model_families
        session_state["lstm_num_regions"] = num_regions
        session_state["lstm_sequence_length"] = sequence_length
        session_state["lstm_target_offset"] = target_offset


def predict_lstm(session_state: Dict, run_id: str) -> np.ndarray:
    """Make predictions using trained LSTM model."""
    from src.trainers.evaluation import save_metrics

    # Get data from session state (stored as DataFrames like TFT)
    test_data = session_state["test_data"]
    targets = session_state["targets"]
    # Prefer encoded LSTM features from final training (ensures scaler/model input size match)
    raw_features = session_state.get("lstm_raw_features", session_state["features"])
    features = session_state.get("lstm_features", session_state["features"])
    categorical_features = session_state.get("lstm_categorical_features", [])

    # Load model
    final_ckpt_path = os.path.join(get_run_root(run_id), "final", "best.ckpt")

    if not os.path.exists(final_ckpt_path):
        raise FileNotFoundError(f"Final model checkpoint not found: {final_ckpt_path}")

    # Get config and scalers from session state
    config = session_state.get("lstm_config")
    scaler_X = session_state.get("lstm_scaler_X")
    scaler_y = session_state.get("lstm_scaler_y")
    sequence_length = session_state.get("lstm_sequence_length", LSTMTrainerConfig().sequence_length)
    target_offset = session_state.get("lstm_target_offset", LSTMTrainerConfig().target_offset)

    if config is None or scaler_X is None or scaler_y is None:
        raise ValueError("LSTM config and scalers not found in session state")

    # Load model
    model = LSTMModel.load_from_checkpoint(final_ckpt_path)
    model.set_lag_scale_buffers(scaler_X, scaler_y)
    model.eval()

    # Ensure test_data has the same encoded feature columns as during training
    # Separate continuous features for one-hot encoding
    continuous_raw_features = [f for f in raw_features if f not in categorical_features]
    non_numeric_cols = session_state.get("lstm_non_numeric_features", [])
    if non_numeric_cols and features != continuous_raw_features:
        X_test = test_data.reindex(columns=continuous_raw_features)
        X_test_enc = pd.get_dummies(X_test, columns=[c for c in non_numeric_cols if c in X_test.columns], dummy_na=True)
        X_test_enc = X_test_enc.reindex(columns=features, fill_value=0.0)
        test_data_enc = pd.concat([test_data.drop(columns=continuous_raw_features, errors="ignore"), X_test_enc], axis=1)
    else:
        test_data_enc = test_data

    # Ensure categorical columns are present
    for col in categorical_features:
        if col in test_data.columns and col not in test_data_enc.columns:
            test_data_enc[col] = test_data[col].values

    all_features = features + categorical_features

    # Create test dataset - autoregressive prediction during inference
    # use_grud_missingness must match training: the checkpoint (loaded above via
    # save_hyperparameters()) already reconstructs the model's GRU-D decay
    # modules correctly, but the dataset itself must also compute real
    # mask/delta/last-observed tensors -- otherwise the model would silently
    # receive all-zero GRU-D inputs instead of erroring.
    lag_indices = model.lag_indices if model.has_lag_features else {}
    test_dataset = LSTMDataset(
        test_data_enc, all_features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        fit_scalers=False,
        categorical_features=categorical_features,
        use_grud_missingness=config.use_grud_missingness,
        lag_indices=lag_indices,
    )

    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=1,
        persistent_workers=False
    )

    # Create trainer for prediction
    trainer = Trainer(
        devices=1,  # Use single device for prediction to avoid distributed issues
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        enable_progress_bar=False,  # Disable progress bar to reduce log clutter
        logger=False
    )

    # Make predictions
    raw_predictions = trainer.predict(model, test_loader)
    predictions_list = [p.cpu().numpy() for p in raw_predictions]
    predictions_array = np.vstack(predictions_list)

    # Post-process predictions (like TFT)
    if predictions_array.ndim == 3 and predictions_array.shape[1] == 1:
        predictions_array = predictions_array.squeeze(axis=1)

    logging.info("Raw predictions shape: %s", predictions_array.shape)

    # Inverse transform predictions
    predictions_unscaled = scaler_y.inverse_transform(predictions_array)

    # Align predictions with test data properly
    # LSTM predictions correspond to sequences within groups, not direct row mapping
    aligned_preds = np.full((len(test_data), len(targets)), np.nan)

    # Process each group separately to handle sequence alignment
    pred_idx = 0
    from configs.data import INDEX_COLUMNS
    group_ids = INDEX_COLUMNS

    for group_name, group_data in test_data.groupby(group_ids):
        group_size = len(group_data)
        group_indices = group_data.index

        num_sequences = max(0, group_size - (sequence_length + target_offset) + 1)

        for i in range(num_sequences):
            if pred_idx < len(predictions_unscaled):
                target_row_idx = group_indices[i + sequence_length - 1 + target_offset]
                data_row_idx = test_data.index.get_loc(target_row_idx)
                aligned_preds[data_row_idx] = predictions_unscaled[pred_idx]
                pred_idx += 1

    logging.info("LSTM prediction completed. Shape: %s", aligned_preds.shape)

    # Get valid (non-NaN) predictions and targets for metrics (like TFT pattern)
    y_test = test_data[targets].values

    # Convert per-capita predictions/targets back to absolute units.
    from src.data.preprocess import denormalize_by_population
    from configs.data import POPULATION_COLUMN
    population = test_data[POPULATION_COLUMN].values
    aligned_preds = denormalize_by_population(aligned_preds, population)
    y_test = denormalize_by_population(y_test, population)

    valid_mask = ~np.isnan(aligned_preds).any(axis=1)
    valid_preds = aligned_preds[valid_mask]
    valid_targets = y_test[valid_mask]

    logging.info("Valid predictions: %d out of %d", len(valid_preds), len(y_test))

    # Extract observed mask for metrics (element-wise)
    from src.data.preprocess import observed_mask_columns
    obs_cols = observed_mask_columns(targets)
    if all(c in test_data.columns for c in obs_cols):
        obs_mask = test_data[obs_cols].values[valid_mask]
    else:
        obs_mask = None

    save_metrics(run_id, valid_targets, valid_preds, observed_mask=obs_mask)

    # Store horizon data for plotting (like TFT pattern)
    session_state["horizon_df"] = test_data
    session_state["horizon_y_true"] = valid_targets

    return aligned_preds


__all__ = [
    "hyperparameter_search_lstm",
    "train_final_lstm",
    "predict_lstm",
    "create_lstm_datasets",
    "create_lstm_dataloaders",
    "create_lstm_model",
    "create_lstm_search_trainer",
    "create_lstm_final_trainer",
]
