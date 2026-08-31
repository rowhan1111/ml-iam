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
        region_scale_loss_weights: Optional[Dict[str, float]] = None,
        aux_head_features: Optional[List[str]] = None,
        log1p_targets: Optional[List[str]] = None,
        region_loss_weights: Optional[Dict[str, float]] = None,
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
        self.aux_head_features = aux_head_features or []

        # Region-scale-aware loss weighting (opt-in, see LSTMTrainerConfig.
        # use_region_scale_loss_weighting): per-row weight looked up by that
        # row's Region_Scale, defaulting to 1.0 for any value not in the map
        # or when the column/weights aren't available at all.
        if region_scale_loss_weights and "Region_Scale" in data.columns:
            self._loss_weight = data["Region_Scale"].map(
                lambda s: region_scale_loss_weights.get(s, 1.0)
            ).to_numpy(dtype=np.float32)
        else:
            self._loss_weight = np.ones(len(data), dtype=np.float32)

        # Per-country loss weighting (opt-in, see LSTMTrainerConfig.
        # use_region_loss_weighting): per-row weight looked up by that row's
        # Region (a specific country/aggregate, more granular than
        # Region_Scale above) -- multiplies into the same _loss_weight, so
        # both mechanisms compose. Region is already ordinal-encoded (int) by
        # the time LSTMDataset sees it, so weights (keyed by name) are looked
        # up via REGION_CATEGORIES' index, defaulting to 1.0 for any region
        # not in the map or not yet in REGION_CATEGORIES (e.g. if it's empty
        # at construction time -- a no-op in that case, not an error).
        if region_loss_weights and "Region" in data.columns:
            from configs.data import REGION_CATEGORIES
            code_to_weight = {
                REGION_CATEGORIES.index(name): w
                for name, w in region_loss_weights.items()
                if name in REGION_CATEGORIES
            }
            if code_to_weight:
                region_weight = data["Region"].map(lambda c: code_to_weight.get(c, 1.0)).to_numpy(dtype=np.float32)
                self._loss_weight = self._loss_weight * region_weight

        # Separate continuous features (to be scaled) from categorical (kept as int codes)
        continuous_features = [f for f in features if f not in self.categorical_features]

        # SHAP-guided auxiliary head targets (opt-in, see LSTMTrainerConfig.
        # use_shap_aux_heads): positions of the requested driver features
        # within continuous_features, so their (already-scaled) values can be
        # read directly out of X_cont_scaled later -- same scale as the
        # model's own inputs, no separate scaler needed. Any name not found
        # among continuous_features is skipped with a warning rather than
        # erroring, since aux features are a config-time convenience list.
        self._aux_col_positions: List[int] = []
        self.aux_feature_names: List[str] = []
        for name in self.aux_head_features:
            if name in continuous_features:
                self._aux_col_positions.append(continuous_features.index(name))
                self.aux_feature_names.append(name)
            else:
                logging.warning(
                    "SHAP aux head feature '%s' not found among continuous features; skipping.", name
                )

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

        # log1p target transform (opt-in, see LSTMTrainerConfig.
        # use_log1p_target_transform): applied to specific zero-inflated/
        # heavy-tailed targets (e.g. Primary Energy|Nuclear) BEFORE scaler_y
        # fit/transform. log1p(0)=0, so this is safe post-NaN-fill; inverted
        # with expm1 right after scaler_y.inverse_transform at predict time
        # (see predict_lstm) -- guarantees non-negative predictions after
        # inversion, unlike plain MSE on the linear scale.
        self.log1p_target_indices: List[int] = [
            targets.index(t) for t in (log1p_targets or []) if t in targets
        ]
        if self.log1p_target_indices:
            y[:, self.log1p_target_indices] = np.log1p(y[:, self.log1p_target_indices])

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
        # last-observed-value) so LSTMModel can decay the input toward the last
        # truly observed value and decay the hidden state, based on elapsed real
        # time (DeltaYears) since that specific feature was last observed --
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
        self.loss_weights = []      # region-scale-aware loss weight (opt-in, else all 1.0)
        self.aux_targets = []       # SHAP-guided aux head targets: driver value ONE STEP BEYOND the window
        self.aux_obs = []           # whether that beyond-window row exists in this group (0/1)
        self.group_info = []

        n_aux = len(self._aux_col_positions)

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
                # A timestep is padding only when EVERY feature is the sentinel
                # (a genuinely padded row is all-sentinel). The old any-feature-
                # equals-sentinel test misfired on real values that happen to
                # land exactly on -1.0: velocity features produced 0.4% such
                # rows, and the step-by-step forward path's batch-level
                # `not mask[:, t].all()` branch amplified that to skipping the
                # LSTM for ~100% of batches at batch_size=2048 -- the root
                # cause of the lstm_35/36 total training stall.
                mask = ~(mask_data == mask_value).all(axis=1) if len(continuous_features) > 0 else pd.Series(True, index=mask_data.index)

                # SHAP-guided aux targets: the driver's value ONE ROW PAST the
                # primary target -- never the window's own last-timestep value,
                # which is already a direct input and would make this circular.
                # Zero-filled + aux_obs=0 when that row falls outside the group
                # (e.g. this window ends at the group's last observation).
                aux_idx = i + sequence_length + target_offset
                if n_aux > 0 and aux_idx < group_size:
                    aux_pos = data.index.get_loc(group_indices[aux_idx])
                    aux_vec = self.X_cont_scaled[aux_pos, self._aux_col_positions]
                    aux_valid = 1.0
                else:
                    aux_vec = np.zeros(n_aux, dtype=np.float32)
                    aux_valid = 0.0

                self.X_sequences.append(torch.FloatTensor(x_seq))
                self.cat_sequences.append(torch.LongTensor(cat_seq))
                self.y_sequences.append(torch.FloatTensor(y_seq))
                self.target_obs.append(torch.FloatTensor(self._obs_mask[target_pos]))
                self.masks.append(torch.FloatTensor(mask.values if hasattr(mask, 'values') else [mask]))
                self.grud_masks.append(torch.FloatTensor(self.grud_mask_full[start_pos:start_pos + sequence_length]))
                self.grud_deltas.append(torch.FloatTensor(self.grud_delta_full[start_pos:start_pos + sequence_length]))
                self.grud_last_obs.append(torch.FloatTensor(self.grud_last_obs_full[start_pos:start_pos + sequence_length]))
                self.loss_weights.append(torch.tensor(self._loss_weight[target_pos], dtype=torch.float32))
                self.aux_targets.append(torch.FloatTensor(aux_vec))
                self.aux_obs.append(torch.tensor(aux_valid, dtype=torch.float32))
                self.group_info.append(group_name)

        self.X_sequences = torch.stack(self.X_sequences)
        self.cat_sequences = torch.stack(self.cat_sequences)
        self.y_sequences = torch.stack(self.y_sequences)
        self.target_obs = torch.stack(self.target_obs)
        self.masks = torch.stack(self.masks)
        self.grud_masks = torch.stack(self.grud_masks)
        self.grud_deltas = torch.stack(self.grud_deltas)
        self.grud_last_obs = torch.stack(self.grud_last_obs)
        self.loss_weights = torch.stack(self.loss_weights)
        self.aux_targets = torch.stack(self.aux_targets)
        self.aux_obs = torch.stack(self.aux_obs)

    def __len__(self):
        return len(self.X_sequences)

    def __getitem__(self, idx):
        return {
            'x': self.X_sequences[idx],
            'cat': self.cat_sequences[idx],
            'y': self.y_sequences[idx],
            'target_obs': self.target_obs[idx],
            'mask': self.masks[idx],
            'grud_mask': self.grud_masks[idx],
            'grud_delta': self.grud_deltas[idx],
            'grud_last_obs': self.grud_last_obs[idx],
            'loss_weight': self.loss_weights[idx],
            'aux_target': self.aux_targets[idx],
            'aux_obs': self.aux_obs[idx],
            'group': self.group_info[idx]
        }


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
        n_aux_heads: int = 0,
        aux_loss_weight: float = 0.0,
        target_weights: Optional[List[float]] = None,
        use_uncertainty_weighting: bool = False,
        film_feature_indices: Optional[List[int]] = None,
        film_hidden_size: int = 32,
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

        # SHAP-guided auxiliary forecasting head(s) (opt-in, see
        # LSTMTrainerConfig.use_shap_aux_heads): a single small linear layer
        # off the same final LSTM representation used for the primary dense
        # head, forecasting each configured driver feature's own value one
        # step beyond the input window. No hidden layer of its own -- kept
        # deliberately small/cheap since it's a regularizer, not a task we
        # care about the accuracy of for its own sake.
        self.n_aux_heads = n_aux_heads
        self.aux_loss_weight = aux_loss_weight
        self.aux_head = nn.Linear(lstm_output_size, n_aux_heads) if n_aux_heads > 0 else None

        # Per-target loss weighting (opt-in, see LSTMTrainerConfig.
        # use_target_loss_weighting): a fixed [output_size] multiplier
        # applied per-target in _masked_mse, ordered to match `targets`.
        # None/all-1.0 (default) is a no-op -- identical to unweighted MSE.
        # persistent=False: NOT part of the saved state_dict, so it's just
        # recomputed fresh from the target_weights hyperparameter (itself
        # saved/restored via save_hyperparameters()) on every load -- keeps
        # checkpoints trained before this feature existed loadable under
        # strict=True (their state_dict has no such key at all).
        if target_weights is not None:
            weight_tensor = torch.tensor(target_weights, dtype=torch.float32)
        else:
            weight_tensor = torch.ones(output_size, dtype=torch.float32)
        self.register_buffer("target_weight_vec", weight_tensor, persistent=False)

        # Uncertainty weighting (Kendall, Gal & Cipolla 2018, "Multi-Task
        # Learning Using Uncertainty to Weigh Losses") -- opt-in (see
        # LSTMTrainerConfig.use_uncertainty_weighting), and a principled
        # replacement for target_weight_vec's hand-picked fixed multipliers:
        # a learnable log-variance per target, combined into the loss as
        # exp(-log_var_j)*mse_j + 0.5*log_var_j in _masked_mse. The
        # regularizer term prevents the trivial "set every weight to 0"
        # collapse. Registered as a real nn.Parameter (trained by the same
        # optimizer as everything else via self.parameters()), and only
        # when the flag is on -- unlike target_weight_vec this is NOT
        # registered when off, so there's no checkpoint-compatibility
        # mismatch (old checkpoints simply have no such key, matching a
        # freshly-constructed off-mode model exactly).
        self.use_uncertainty_weighting = use_uncertainty_weighting
        if self.use_uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(output_size, dtype=torch.float32))

        # FiLM conditioning (Perez et al. 2018, "FiLM: Visual Reasoning with a
        # General Conditioning Layer"), opt-in via
        # LSTMTrainerConfig.use_film_conditioning. Motivation: SHAP shows
        # Price|Carbon is the #1 driver for all 9 targets by a 2-4x margin --
        # it behaves like a REGIME variable (a carbon price crossing a
        # threshold changes the dynamics, not just the level), yet it enters
        # as 1 of 84 equal input columns. FiLM instead lets it modulate the
        # shared representation multiplicatively:
        #     h' = (1 + gamma(c)) * h + beta(c)
        # Conditioning vector c is [last-timestep value, window mean] per
        # configured feature, so it is independent of sequence_length.
        # The output layer is ZERO-initialised, so gamma=beta=0 and the layer
        # is an exact identity at step 0 -- it can only depart from the
        # unconditioned model if that actually reduces loss.
        film_feature_indices = film_feature_indices or []
        self.film_feature_dim = len(film_feature_indices)
        if self.film_feature_dim > 0:
            self.register_buffer(
                "film_feature_indices",
                torch.tensor(film_feature_indices, dtype=torch.long),
            )
            film_out = nn.Linear(film_hidden_size, 2 * lstm_output_size)
            nn.init.zeros_(film_out.weight)
            nn.init.zeros_(film_out.bias)
            self.film_generator = nn.Sequential(
                nn.Linear(2 * self.film_feature_dim, film_hidden_size),
                nn.ReLU(),
                film_out,
            )
            logging.info(
                "LSTMModel: FiLM conditioning ENABLED on %d feature(s), "
                "modulating a %d-dim representation (identity at init)",
                self.film_feature_dim, lstm_output_size,
            )
        else:
            self.film_generator = None

        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.scheduler_name = scheduler
        self.scheduler_params = scheduler_params or {}

        # GRU-D-style missingness handling (Che et al. 2018). gamma_x is a
        # diagonal (per-feature) decay applied to the input toward the last
        # observed value; gamma_h is a full Linear decay applied to the hidden
        # state before each LSTM step. Both use gamma = exp(-relu(W*delta + b)),
        # so delta=0 (just observed) gives gamma=1 (no decay) and larger gaps
        # decay toward 0. Forces a step-by-step LSTM loop (see forward()) since
        # the decay must be recomputed every timestep.
        grud_feature_indices = grud_feature_indices or []
        self.use_grud_missingness = use_grud_missingness and len(grud_feature_indices) > 0
        self.grud_feature_dim = len(grud_feature_indices)
        if self.use_grud_missingness:
            self.register_buffer(
                "grud_feature_indices", torch.tensor(grud_feature_indices, dtype=torch.long)
            )
            self.grud_gamma_x_weight = nn.Parameter(torch.zeros(self.grud_feature_dim))
            # Small positive bias so gamma_x~1 (near-zero decay) at init while
            # still unblocking gradient flow through the ReLU immediately.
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

    def _film_cond(self, raw_exogenous_seq):
        """Build the FiLM conditioning vector from the raw (pre-embedding)
        continuous inputs: [last-timestep value, window mean] per feature."""
        if self.film_generator is None:
            return None
        c = raw_exogenous_seq.index_select(-1, self.film_feature_indices)  # [B,T,n]
        return torch.cat([c[:, -1, :], c.mean(dim=1)], dim=-1)             # [B,2n]

    def _head(self, repr_, cond):
        """Dense head, with FiLM modulation of the representation when enabled."""
        if self.film_generator is not None and cond is not None:
            gamma, beta = self.film_generator(cond).chunk(2, dim=-1)
            repr_ = (1.0 + gamma) * repr_ + beta
        return self.dense(repr_)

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

    def forward(self, exogenous_seq, mask=None, cat_indices=None,
                grud_mask=None, grud_delta=None, grud_last_obs=None,
                return_aux=False, **_kwargs):
        """LSTM forward pass.

        Uses a fast single batched LSTM call by default. When
        ``use_grud_missingness`` is enabled (and grud_mask/delta/last_obs are
        given with nonzero feature width), steps through the sequence one
        timestep at a time instead, decaying the GRU-D-eligible input columns
        and the hidden/cell state based on elapsed time since each was last
        truly observed -- that per-timestep decay can't happen in one batched
        LSTM call.

        Args:
            exogenous_seq: Continuous features [batch_size, seq_len, exogenous_size]
            mask: Optional mask for variable-length sequences
            cat_indices: Categorical indices [batch_size, seq_len, num_cat_features]
            grud_mask/grud_delta/grud_last_obs: [batch_size, seq_len, grud_feature_dim],
                only used when self.use_grud_missingness.
            return_aux: If True and self.aux_head is set, also run the
                SHAP-guided auxiliary head off the same final representation
                used for the primary prediction, returning
                (primary_pred, aux_pred) instead of just primary_pred. Every
                existing caller (predict_step, test_step, SHAP wrapper) uses
                the default False and is unaffected.
        """
        batch_size, seq_len, _ = exogenous_seq.size()

        # FiLM conditioning is read from the RAW continuous inputs, before
        # embeddings are appended (appending does not shift earlier indices,
        # but taking it here keeps the indices unambiguous).
        film_cond = self._film_cond(exogenous_seq)

        # Compute embeddings and concatenate with continuous features
        emb = self._embed_categoricals(cat_indices)
        if emb is not None:
            exogenous_seq = torch.cat([exogenous_seq, emb], dim=-1)

        use_grud = (
            self.use_grud_missingness
            and grud_mask is not None and grud_delta is not None and grud_last_obs is not None
            and grud_mask.shape[-1] > 0
        )

        def _maybe_with_aux(primary, final_repr):
            if not return_aux:
                return primary
            aux_pred = self.aux_head(final_repr) if self.aux_head is not None else None
            return primary, aux_pred

        if not use_grud:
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
                final_repr = lstm_out2[:, 0, :]
                return _maybe_with_aux(self._head(final_repr, film_cond), final_repr)
            return _maybe_with_aux(self._head(last_output, film_cond), last_output)

        # --- Step-by-step path: needed for GRU-D's per-timestep input/hidden decay. ---
        hidden = None
        cell = None
        predictions = []
        final_repr = None
        for t in range(seq_len):
            u_t = exogenous_seq[:, t, :].clone()  # clone so we can modify

            delta_t = grud_delta[:, t, :]      # [batch_size, grud_feature_dim]
            mask_t = grud_mask[:, t, :]
            last_obs_t = grud_last_obs[:, t, :]

            # Input decay: x_hat = m * x_observed + (1-m) * gamma_x * x_last_obs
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
                current_pred = predictions[-1] if predictions else torch.zeros(
                    batch_size, self.output_size, device=u_t.device, dtype=u_t.dtype
                )
                # final_repr stays whatever it was (or None on the very first
                # step) -- this step contributed no new representation.
            else:
                lstm_out, (hidden, cell) = self.lstm(v_t, (hidden, cell) if hidden is not None else None)
                final_repr = lstm_out[:, 0, :]
                current_pred = self._head(final_repr, film_cond)

            predictions.append(current_pred)

        if getattr(self, "target_offset", 0) and self.target_offset > 0:
            # Optional forecast step -- one step beyond the window, no further
            # GRU-D decay applied (no future delta/mask available), same as
            # the fast path's extra step.
            u_forecast = exogenous_seq[:, -1, :].clone()
            v_t = u_forecast.unsqueeze(1)
            lstm_out2, _ = self.lstm(v_t, (hidden, cell) if hidden is not None else None)
            final_repr = lstm_out2[:, 0, :]
            return _maybe_with_aux(self._head(final_repr, film_cond), final_repr)
        return _maybe_with_aux(predictions[-1], final_repr)

    def _masked_mse(self, y_hat, y, target_obs, sample_weight=None):
        """MSE masked to originally-observed target elements only.

        sample_weight: optional [batch] per-row weight (e.g. region-scale-aware
        or per-country loss weighting -- LSTMTrainerConfig.
        use_region_scale_loss_weighting / use_region_loss_weighting). Defaults
        to all-1.0 from LSTMDataset when both are off, so this is a no-op
        unless one is enabled. Orthogonal to (and composes with) the
        per-target weighting below since it operates on rows, not targets.

        Per-target weighting is either a fixed multiplier (self.target_weight_vec,
        see LSTMTrainerConfig.use_target_loss_weighting) or, when
        self.use_uncertainty_weighting is set, a learned one (Kendall, Gal &
        Cipolla 2018): each target's own masked MSE is computed separately,
        then combined as exp(-log_var_j)*mse_j + 0.5*log_var_j -- the
        regularizer term stops the trivial "set every weight to 0" collapse.
        Both default to a no-op (all-1.0 / uncertainty weighting off).
        """
        sq_err = (y_hat - y) ** 2
        weighted_obs = target_obs
        if sample_weight is not None:
            weighted_obs = weighted_obs * sample_weight.unsqueeze(-1)

        if self.use_uncertainty_weighting:
            per_target_num = (sq_err * weighted_obs).sum(dim=0)       # [n_targets]
            per_target_den = weighted_obs.sum(dim=0).clamp(min=1)     # [n_targets]
            per_target_mse = per_target_num / per_target_den
            precision = torch.exp(-self.log_vars)
            return (precision * per_target_mse + 0.5 * self.log_vars).sum()

        weighted_obs = weighted_obs * self.target_weight_vec
        return (sq_err * weighted_obs).sum() / weighted_obs.sum().clamp(min=1)

    def _plain_masked_mse(self, y_hat, y, target_obs):
        """Unweighted masked MSE -- a pure accuracy signal, for monitoring only.

        Deliberately ignores every weighting the training loss applies:
        uncertainty weighting, region-scale/per-country sample weights, and
        fixed per-target weights.  Averages each target's own masked MSE with
        equal weight (matching the "R2 per-target avg" reporting convention)
        so densely-observed targets cannot dominate.

        Motivation (2026-08-31, lstm_45 checkpoint decomposition): under
        uncertainty weighting the logged val_loss is
        sum_j[exp(-log_var_j)*mse_j + 0.5*log_var_j], and at the saved epoch
        the 0.5*sum(log_vars) term was -15.59 against an accuracy term of
        +7.08 -- i.e. the confidence/regularizer term carries roughly twice
        the magnitude of the accuracy term.  val_loss therefore improves when
        the model becomes more *confident*, not only when it becomes more
        *accurate*, yet it is what early stopping and best-checkpoint
        selection optimize against.  Logging this alongside makes the two
        separable, and LSTMTrainerConfig.checkpoint_monitor can select it.
        """
        sq_err = (y_hat - y) ** 2
        per_target_num = (sq_err * target_obs).sum(dim=0)
        per_target_den = target_obs.sum(dim=0).clamp(min=1)
        return (per_target_num / per_target_den).mean()

    def _step_with_optional_aux(self, batch, log_name):
        """Shared primary(+aux) loss computation for training_step/validation_step.

        When self.aux_head is set, also runs the SHAP-guided auxiliary head
        (see LSTMTrainerConfig.use_shap_aux_heads) and adds its masked MSE
        (weighted by self.aux_loss_weight) to the primary loss -- logged
        together as '{log_name}_loss' (the value early stopping/checkpointing
        actually optimizes against), with the primary-only component also
        logged separately as '{log_name}_loss_primary' purely for comparing
        against runs without aux heads. No effect when aux_head is None
        (default): identical to the pre-aux-head behavior.
        """
        x, y, mask = batch['x'], batch['y'], batch['mask']
        cat = batch.get('cat', None)
        target_obs = batch.get('target_obs', None)
        use_aux = self.aux_head is not None

        out = self(x, mask, cat_indices=cat, grud_mask=batch.get('grud_mask'),
                   grud_delta=batch.get('grud_delta'), grud_last_obs=batch.get('grud_last_obs'),
                   return_aux=use_aux)
        y_hat, aux_hat = out if use_aux else (out, None)

        if target_obs is not None:
            primary_loss = self._masked_mse(y_hat, y, target_obs, sample_weight=batch.get('loss_weight'))
        else:
            primary_loss = F.mse_loss(y_hat, y)

        loss = primary_loss
        if use_aux and aux_hat is not None:
            aux_target = batch.get('aux_target')
            aux_obs = batch.get('aux_obs')
            if aux_target is not None and aux_obs is not None:
                aux_mask = aux_obs.unsqueeze(-1).expand_as(aux_hat)
                aux_loss = ((aux_hat - aux_target) ** 2 * aux_mask).sum() / aux_mask.sum().clamp(min=1)
                loss = primary_loss + self.aux_loss_weight * aux_loss
                self.log(f'{log_name}_loss_primary', primary_loss, sync_dist=True)
                self.log(f'{log_name}_loss_aux', aux_loss, sync_dist=True)

        self.log(f'{log_name}_loss', loss, prog_bar=True, sync_dist=True)
        # Unweighted accuracy companion -- see _plain_masked_mse. Always
        # logged; only *monitored* when checkpoint_monitor selects it.
        if target_obs is not None:
            self.log(f'{log_name}_mse', self._plain_masked_mse(y_hat, y, target_obs),
                     sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step_with_optional_aux(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step_with_optional_aux(batch, 'val')

    def test_step(self, batch, batch_idx):
        x, y, mask = batch['x'], batch['y'], batch['mask']
        cat = batch.get('cat', None)
        target_obs = batch.get('target_obs', None)

        y_hat = self(x, mask, cat_indices=cat, grud_mask=batch.get('grud_mask'),
                     grud_delta=batch.get('grud_delta'), grud_last_obs=batch.get('grud_last_obs'))
        if target_obs is not None:
            loss = self._masked_mse(y_hat, y, target_obs)
        else:
            loss = F.mse_loss(y_hat, y)
        self.log('test_loss', loss, sync_dist=True)
        return y_hat

    def predict_step(self, batch, batch_idx):
        x, mask = batch['x'], batch['mask']
        cat = batch.get('cat', None)

        return self(x, mask, cat_indices=cat, grud_mask=batch.get('grud_mask'),
                     grud_delta=batch.get('grud_delta'), grud_last_obs=batch.get('grud_last_obs'))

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


def _resolve_region_scale_weights(cfg):
    """Pick the region-scale weight dict a config asks for.

    Two derivations are available (see configs/models/lstm.py): the shipped
    frequency-based weights, and error-contribution-derived ones. Returns None
    when region-scale weighting is off entirely.
    """
    if not getattr(cfg, "use_region_scale_loss_weighting", False):
        return None
    if getattr(cfg, "use_error_derived_region_scale_weights", False):
        return cfg.region_scale_loss_weights_error_derived
    return cfg.region_scale_loss_weights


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
    region_scale_loss_weights: Optional[Dict[str, float]] = None,
    aux_head_features: Optional[List[str]] = None,
    log1p_targets: Optional[List[str]] = None,
    region_loss_weights: Optional[Dict[str, float]] = None,
) -> Tuple[LSTMDataset, LSTMDataset]:
    """Create LSTM datasets for training and validation with proper group handling."""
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

    train_dataset = LSTMDataset(
        train_data_enc, all_features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        mask_value=mask_value,
        fit_scalers=True,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        region_scale_loss_weights=region_scale_loss_weights,
        aux_head_features=aux_head_features,
        log1p_targets=log1p_targets,
        region_loss_weights=region_loss_weights,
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
        region_scale_loss_weights=region_scale_loss_weights,
        aux_head_features=aux_head_features,
        log1p_targets=log1p_targets,
        region_loss_weights=region_loss_weights,
    )

    return train_dataset, val_dataset, encoded_features


def create_lstm_dataloaders(
    train_dataset: LSTMDataset,
    val_dataset: LSTMDataset,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """Create data loaders for LSTM training."""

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
    n_aux_heads: int = 0,
    target_weights: Optional[List[float]] = None,
    film_feature_indices: Optional[List[int]] = None,
) -> LSTMModel:
    """Create LSTM model with given configuration.

    Args:
        features: Continuous (encoded) feature names — categoricals are handled via embeddings.
        grud_feature_indices: Positions within ``features`` of the GRU-D-eligible
            continuous columns (only used when config.use_grud_missingness).
        n_aux_heads: Number of SHAP-guided auxiliary head outputs (only used
            when config.use_shap_aux_heads; see LSTMDataset.aux_feature_names).
        target_weights: Per-target loss multipliers, ordered to match `targets`
            (only used when config.use_target_loss_weighting).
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
        n_aux_heads=n_aux_heads,
        aux_loss_weight=config.shap_aux_loss_weight,
        target_weights=target_weights,
        use_uncertainty_weighting=config.use_uncertainty_weighting,
        film_feature_indices=film_feature_indices,
        film_hidden_size=config.film_hidden_size,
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
    """Create trainer for final LSTM model training with early stopping.

    The monitored quantity is LSTMTrainerConfig.checkpoint_monitor -- either
    the training loss itself ("val_loss", the default) or the unweighted
    accuracy companion ("val_mse"). See LSTMModel._plain_masked_mse for why
    the two can disagree under uncertainty weighting.
    """
    monitor = getattr(config, "checkpoint_monitor", "val_loss") or "val_loss"
    early_stop = EarlyStopping(
        monitor=monitor, patience=config.final_patience, mode="min",
    )
    checkpoint = ModelCheckpoint(
        dirpath=os.path.dirname(ckpt_path),
        filename=os.path.splitext(os.path.basename(ckpt_path))[0],
        monitor=monitor,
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
        train_dataset, val_dataset, encoded_features = create_lstm_datasets(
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
        test_dataset, _, _ = create_lstm_datasets(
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
                sequence_length = int(params.get("sequence_length", LSTMTrainerConfig().sequence_length))
                train_dataset, val_dataset, model_features = create_lstm_datasets(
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
                )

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

    # Regime knobs: search trials must train under the SAME regime as
    # train_final_lstm (GRU-D, region-scale weighting, log1p targets,
    # uncertainty weighting), or the search tunes hyperparameters for a
    # model we don't actually use. Read once from config defaults, exactly
    # like train_final_lstm does.
    _regime = LSTMTrainerConfig()
    _region_scale_w = _resolve_region_scale_weights(_regime)
    _log1p = _regime.log1p_transform_targets if _regime.use_log1p_target_transform else None

    # Datasets depend only on sequence_length among the searched params, and
    # each build costs minutes (GRU-D array construction) and up to ~0.8GB of
    # stacked tensors. So: sample all trials up front, sort by sequence_length,
    # and keep exactly ONE dataset alive at a time -- rebuilding only when
    # seq_len changes. That's 4 builds instead of 48, without the ~2.4GB of
    # holding every seq_len variant simultaneously.
    _sampled = sorted(
        ParameterSampler(search_cfg.param_dist, n_iter=search_cfg.search_iter_n, random_state=0),
        key=lambda p: int(p.get("sequence_length", _regime.sequence_length)),
    )
    _cur_seq_len = None
    _cur_datasets = None

    def _datasets_for(seq_len: int):
        nonlocal _cur_seq_len, _cur_datasets
        if seq_len != _cur_seq_len:
            _cur_datasets = None  # drop the previous one before building the next
            import gc; gc.collect()
            _cur_datasets = create_lstm_datasets(
                train_data, val_data, features, targets,
                sequence_length=seq_len, target_offset=_regime.target_offset,
                categorical_features=categorical_features,
                use_grud_missingness=_regime.use_grud_missingness,
                region_scale_loss_weights=_region_scale_w,
                log1p_targets=_log1p,
            )
            _cur_seq_len = seq_len
        return _cur_datasets

    for i, params in enumerate(_sampled):
        logging.info(f"LSTM Search Iteration {i+1}/{search_cfg.search_iter_n} - Params: {params}")

        sequence_length = int(params.get("sequence_length", _regime.sequence_length))
        train_dataset, val_dataset, model_features = _datasets_for(sequence_length)
        grud_feature_indices = [model_features.index(n) for n in train_dataset.grud_feature_names]

        # Create data loaders. num_workers=1 during search: the default 4 forks
        # 4 processes per loader (8 total, each touching dataset pages), which
        # is the dominant RAM cost of a search trial. The dataset is already
        # fully materialized in memory, so extra workers buy little here.
        batch_size = params.get("batch_size", 32)
        train_loader, val_loader = create_lstm_dataloaders(
            train_dataset, val_dataset, batch_size=batch_size, num_workers=1
        )

        # Create model with search parameters
        embedding_dim = params.get("embedding_dim", _regime.embedding_dim)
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
            use_grud_missingness=_regime.use_grud_missingness,
            use_uncertainty_weighting=_regime.use_uncertainty_weighting,
            max_epochs=20,  # Reduced for search
            patience=3,  # Reduced for search
            devices=1  # Use single device for sequential search
        )

        output_size = len(targets)

        model = create_lstm_model(
            model_features, output_size, config,
            num_model_families=num_model_families, num_regions=num_regions,
            grud_feature_indices=grud_feature_indices,
        )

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
        search_results.append({**params, "val_loss": val_loss, "trial_id": i})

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
    """Train final LSTM model using the same train/val split as the search.

    Uses train_data for training and val_data for early stopping, matching
    the exact data regime the hyperparameter search used to select best_params.
    Per-epoch metrics are logged via CSVLogger.

    Under DDP, only rank 0 logs metrics and saves artifacts to session_state.
    All ranks build the dataset and model (cheap) so trainer.fit() can proceed.
    """

    primary = _is_primary_rank()
    categorical_features = categorical_features or []

    # Sanitise best_params: CSV round-trips and pandas may turn ints into
    # floats (e.g. batch_size=128.0).  Convert whole-number floats back to int.
    best_params = {
        k: int(v) if isinstance(v, float) and v == int(v) else v
        for k, v in best_params.items()
    }

    if features is None:
        from configs.data import NON_FEATURE_COLUMNS, INDEX_COLUMNS
        exclude_columns = NON_FEATURE_COLUMNS + INDEX_COLUMNS + ['Step']
        features = [col for col in train_data.columns if col not in targets and col not in exclude_columns]

    sequence_length = int(best_params.get("sequence_length", LSTMTrainerConfig().sequence_length))
    target_offset = int(best_params.get("target_offset", LSTMTrainerConfig().target_offset))
    # GRU-D and region-scale loss weighting aren't part of the hyperparameter
    # search space -- read them straight from the config defaults (opt-in,
    # off unless set in configs/models/lstm.py).
    use_grud_missingness = LSTMTrainerConfig().use_grud_missingness
    _default_cfg = LSTMTrainerConfig()
    region_scale_loss_weights = _resolve_region_scale_weights(_default_cfg)
    aux_head_features = (
        _default_cfg.shap_aux_head_features if _default_cfg.use_shap_aux_heads else None
    )
    target_weights = None
    if _default_cfg.use_target_loss_weighting and _default_cfg.use_uncertainty_weighting:
        logging.warning(
            "Both use_target_loss_weighting and use_uncertainty_weighting are set -- "
            "uncertainty weighting supersedes the fixed target_loss_weights (which "
            "will be ignored) rather than compounding with it."
        )
    elif _default_cfg.use_target_loss_weighting:
        target_weights = [_default_cfg.target_loss_weights.get(t, 1.0) for t in targets]
    log1p_targets = (
        _default_cfg.log1p_transform_targets if _default_cfg.use_log1p_target_transform else None
    )
    region_loss_weights = (
        _default_cfg.region_loss_weights if _default_cfg.use_region_loss_weighting else None
    )

    # Use the same train/val split as the search phase: scalers fit on train_data
    train_dataset, val_dataset, encoded_features = create_lstm_datasets(
        train_data, val_data, features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        region_scale_loss_weights=region_scale_loss_weights,
        aux_head_features=aux_head_features,
        log1p_targets=log1p_targets,
        region_loss_weights=region_loss_weights,
    )
    non_numeric_cols = _infer_non_numeric_feature_columns(train_data, [f for f in features if f not in categorical_features])
    grud_feature_indices = [encoded_features.index(name) for name in train_dataset.grud_feature_names]

    batch_size = best_params.get("batch_size", 32)
    train_loader, val_loader = create_lstm_dataloaders(
        train_dataset, val_dataset, batch_size=batch_size,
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
        use_shap_aux_heads=_default_cfg.use_shap_aux_heads,
        shap_aux_loss_weight=_default_cfg.shap_aux_loss_weight,
    )

    output_size = len(targets)
    n_aux_heads = len(train_dataset.aux_feature_names)

    film_feature_indices = []
    if _default_cfg.use_film_conditioning:
        missing = [f for f in _default_cfg.film_conditioning_features if f not in encoded_features]
        if missing:
            logging.warning("FiLM conditioning features not found, ignoring: %s", missing)
        film_feature_indices = [encoded_features.index(f)
                                for f in _default_cfg.film_conditioning_features
                                if f in encoded_features]

    model = create_lstm_model(
        encoded_features, output_size, config,
        num_model_families=num_model_families,
        num_regions=num_regions,
        grud_feature_indices=grud_feature_indices,
        n_aux_heads=n_aux_heads,
        target_weights=target_weights,
        film_feature_indices=film_feature_indices,
    )

    # Create final trainer with early stopping and CSV logging
    final_dir = os.path.join(get_run_root(run_id), "final")
    os.makedirs(final_dir, exist_ok=True)

    final_ckpt_path = os.path.join(final_dir, "best.ckpt")
    log_dir = os.path.join(final_dir, "logs")
    trainer = create_lstm_final_trainer(config, ckpt_path=final_ckpt_path, log_dir=log_dir)

    if primary:
        logging.info(
            "LSTM final training: train=%d val=%d, "
            "up to %d epochs with early stopping (patience=%d)",
            len(train_dataset), len(val_dataset),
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
        session_state["lstm_use_grud_missingness"] = use_grud_missingness
        session_state["lstm_use_region_scale_loss_weighting"] = _default_cfg.use_region_scale_loss_weighting
        session_state["lstm_use_shap_aux_heads"] = _default_cfg.use_shap_aux_heads
        session_state["lstm_use_target_loss_weighting"] = _default_cfg.use_target_loss_weighting
        session_state["lstm_log1p_targets"] = log1p_targets
        session_state["lstm_use_region_loss_weighting"] = _default_cfg.use_region_loss_weighting
        session_state["lstm_use_uncertainty_weighting"] = _default_cfg.use_uncertainty_weighting
        session_state["lstm_use_film_conditioning"] = _default_cfg.use_film_conditioning
        session_state["lstm_shap_aux_head_features"] = train_dataset.aux_feature_names


def predict_lstm(session_state: Dict, run_id: str) -> np.ndarray:
    """Make predictions using trained LSTM model via batched Trainer.predict."""
    from src.trainers.evaluation import save_metrics
    from configs.data import INDEX_COLUMNS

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
    use_grud_missingness = session_state.get("lstm_use_grud_missingness", LSTMTrainerConfig().use_grud_missingness)
    log1p_targets = session_state.get("lstm_log1p_targets")

    if config is None or scaler_X is None or scaler_y is None:
        raise ValueError("LSTM config and scalers not found in session state")

    # Load model
    model = LSTMModel.load_from_checkpoint(final_ckpt_path)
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

    group_ids = INDEX_COLUMNS

    all_features = features + categorical_features
    test_dataset = LSTMDataset(
        test_data_enc, all_features, targets,
        sequence_length=sequence_length,
        target_offset=target_offset,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        fit_scalers=False,
        categorical_features=categorical_features,
        use_grud_missingness=use_grud_missingness,
        log1p_targets=log1p_targets,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=1,
        persistent_workers=False
    )

    trainer = Trainer(
        devices=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        enable_progress_bar=False,
        logger=False
    )

    raw_predictions = trainer.predict(model, test_loader)
    predictions_list = [p.cpu().numpy() for p in raw_predictions]
    predictions_array = np.vstack(predictions_list)

    if predictions_array.ndim == 3 and predictions_array.shape[1] == 1:
        predictions_array = predictions_array.squeeze(axis=1)

    predictions_unscaled = scaler_y.inverse_transform(predictions_array)

    # Invert log1p on whichever targets it was applied to (see LSTMDataset,
    # LSTMTrainerConfig.use_log1p_target_transform) -- expm1 also guarantees
    # non-negative predictions for those targets, unlike the raw linear scale.
    if log1p_targets:
        log1p_indices = [targets.index(t) for t in log1p_targets if t in targets]
        if log1p_indices:
            predictions_unscaled[:, log1p_indices] = np.expm1(predictions_unscaled[:, log1p_indices])

    aligned_preds = np.full((len(test_data), len(targets)), np.nan)
    pred_idx = 0
    for _group_name, group_data in test_data.groupby(group_ids):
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

    # Pass all rows to save_metrics — it handles NaN per-target internally.
    # Filtering with .any(axis=1) would drop rows where only SOME targets
    # are NaN, biasing per-target R² toward well-covered regions.
    from src.data.preprocess import observed_mask_columns
    obs_cols = observed_mask_columns(targets)
    if all(c in test_data.columns for c in obs_cols):
        obs_mask = test_data[obs_cols].values
    else:
        obs_mask = None

    save_metrics(run_id, y_test, aligned_preds, test_data=test_data,
                 observed_mask=obs_mask, population=population)

    # Store horizon data for plotting (like TFT pattern)
    session_state["horizon_df"] = test_data
    session_state["horizon_y_true"] = y_test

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
