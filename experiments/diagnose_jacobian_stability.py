"""
Step-0 diagnostic (no retraining). Tests the "train-short/evaluate-long resonance"
hypothesis for the sawtooth divergence artifact (see the brainstorming handoff doc)
directly: computes the local Jacobian of the one-step prediction function with
respect to its own lag features (prev_<target>, prev2_<target>), evaluated at real
points along a real (Model, Scenario, Region) group's reported history, and
eigen-decomposes the implied 2nd-order linear recurrence.

If the dominant eigenvalue of that recurrence has magnitude close to or above 1
(especially with a negative real part -- the signature of alternation), that's a
direct sign of a resonant/oscillatory mode in the learned recurrence, concentrated
in exactly the targets/models the sawtooth was found in.

IMPORTANT scope note (deviates from a first-draft version of this diagnostic that
omitted GRU-D/categorical context): this evaluates the model's REAL one-step
function at each point -- i.e. with the same GRU-D mask/delta/last-observed
tensors and categorical (Region, Model_Family) embeddings the real autoregressive
rollout actually uses at that position -- not a GRU-D-disabled fast-path
approximation of it. Hidden/cell state is re-initialized fresh per evaluated
timestep (a local-Jacobian simplification: we're asking "how does the one-step
map respond to its own recursive inputs near this operating point," holding
other context fixed, which is the standard local-stability-analysis framing for
a nonlinear recurrence -- not simulating the full rollout's carried-over hidden
state).

Usage:
    python experiments/diagnose_jacobian_stability.py --run-id lstm_09 \
        --model "WITCH 5.0" --scenario CO_Bridge --region USA
"""
import argparse
import logging

import numpy as np
import pandas as pd
import torch

logging.basicConfig(level=logging.WARNING)  # quiet the usual pipeline INFO noise
logger = logging.getLogger(__name__)


def load_run_and_group(run_id: str, model_name: str, scenario: str, region: str):
    """Load a trained LSTM checkpoint plus one real (Model,Scenario,Region) group's
    real reported history, prepared exactly like the real autoregressive rollout
    (experiments/inference_for_one_region.py::_infer_lstm) prepares it -- same
    missingness indicators, same categorical encoding/vocab, same GRU-D tensors,
    same scalers -- so the Jacobian below reflects the actual rollout function.

    Returns (model, features, targets, x_seq, cat_seq, grud_mask, grud_delta,
    grud_last_obs, years) where the tensors are [1, group_len, ...] (batch dim 1)
    covering the group's entire real Year-ordered history.
    """
    from experiments.inference_for_one_region import load_artifacts, encode_categorical_columns
    from src.data.preprocess import add_missingness_indicators, set_region_categories
    from src.trainers.lstm_trainer import LSTMDataset
    from src.utils.run_store import RunStore
    from configs.data import INDEX_COLUMNS, REGION_CATEGORIES

    model_type, artifacts = load_artifacts(run_id)
    if model_type != "lstm":
        raise ValueError(f"Jacobian diagnostic only supports LSTM runs, got {model_type}")

    store = RunStore(run_id)
    cache = store.load_processed_data()
    if not REGION_CATEGORIES and "Region" in cache.columns:
        set_region_categories(cache["Region"])

    group = cache[
        (cache["Model"] == model_name) & (cache["Scenario"] == scenario) & (cache["Region"] == region)
    ].copy()
    if group.empty:
        raise ValueError(f"No real rows found for Model={model_name!r} Scenario={scenario!r} Region={region!r}")
    group["Year"] = group["Year"].astype(int)
    group = group.sort_values("Year").reset_index(drop=True)

    features = artifacts["features"]  # continuous (encoded) feature list, matches training
    categorical_features = artifacts.get("categorical_features", [])

    group, features_with_missing = add_missingness_indicators(group, features)
    group = encode_categorical_columns(group, model_family_categories=artifacts.get("model_family_categories"))

    scaler_X = artifacts["scaler_X"]
    scaler_feature_names = list(scaler_X.feature_names_in_) if hasattr(scaler_X, "feature_names_in_") else []
    for col in features_with_missing:
        if col in group.columns and col not in ("Region", "Model_Family"):
            fill_val = (
                scaler_X.mean_[scaler_feature_names.index(col)]
                if col in scaler_feature_names else 0.0
            )
            group[col] = group[col].fillna(fill_val)

    all_features = features + [c for c in categorical_features if c not in features]
    for col in all_features:
        if col not in group.columns:
            group[col] = 0.0
    if "Step" not in group.columns:
        group["Step"] = np.arange(len(group))
    if "DeltaYears" not in group.columns:
        group["DeltaYears"] = group["Year"].diff().fillna(0).astype(int)

    model = artifacts["model"].to("cpu")  # small single-timestep calls; avoid device juggling
    scaler_y = artifacts["scaler_y"]
    lag_indices = model.lag_indices if model.has_lag_features else {}
    group_len = len(group)

    ds = LSTMDataset(
        group, all_features, artifacts["targets"],
        group_ids=INDEX_COLUMNS, sequence_length=group_len, target_offset=0,
        scaler_X=scaler_X, scaler_y=scaler_y, fit_scalers=False,
        categorical_features=categorical_features,
        # Reads the flag directly off the loaded checkpoint's own saved
        # hyperparameters (LSTMModel.__init__'s save_hyperparameters()),
        # not the reconstructed LSTMTrainerConfig -- train_meta's saved
        # "lstm_config" dict doesn't carry use_grud_missingness, so that
        # config object silently falls back to the dataclass default
        # (True) rather than the run's actual value. Correct by
        # coincidence for lstm_09 but not robust in general.
        use_grud_missingness=model.use_grud_missingness,
        lag_indices=lag_indices,
    )
    if len(ds) != 1:
        raise RuntimeError(
            f"Expected exactly 1 full-history sequence from this group, got {len(ds)} -- "
            "the group may have gaps LSTMDataset's windowing doesn't expect."
        )
    item = ds[0]
    return (
        model, features, artifacts["targets"],
        item["x"].unsqueeze(0), item["cat"].unsqueeze(0),
        item["grud_mask"].unsqueeze(0), item["grud_delta"].unsqueeze(0), item["grud_last_obs"].unsqueeze(0),
        group["Year"].values,
    )


def local_jacobian_for_target(model, x_t, cat_t, grud_mask_t, grud_delta_t, grud_last_obs_t,
                               lag_idx_pair, target_idx, device="cpu"):
    """d(pred_target)/d(prev_target, prev2_target) at one real timestep, holding
    every other input (including this timestep's real GRU-D/categorical context)
    fixed. x_t/cat_t/grud_*_t: single-timestep tensors, shape [1, F]/[1, C]/[1, G].
    Returns a length-2 numpy vector: [d(pred)/d(prev), d(pred)/d(prev2)].
    """
    x_t = x_t.clone().detach().to(device)
    cat_t = cat_t.to(device)
    grud_mask_t = grud_mask_t.to(device)
    grud_delta_t = grud_delta_t.to(device)
    grud_last_obs_t = grud_last_obs_t.to(device)

    def f(lag_vals):
        x = x_t.clone()
        x[0, lag_idx_pair[0]] = lag_vals[0]
        x[0, lag_idx_pair[1]] = lag_vals[1]
        out = model(
            x.unsqueeze(1), teacher_forcing=True, cat_indices=cat_t.unsqueeze(1),
            grud_mask=grud_mask_t.unsqueeze(1), grud_delta=grud_delta_t.unsqueeze(1),
            grud_last_obs=grud_last_obs_t.unsqueeze(1),
            return_all_timesteps=False,
        )
        return out[0, target_idx]

    lag_vals = torch.stack([x_t[0, lag_idx_pair[0]], x_t[0, lag_idx_pair[1]]]).clone().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(f, lag_vals)
    return jac.detach().cpu().numpy()


def eigen_summary(jac_vec):
    """jac_vec = [d(pred)/d(prev), d(pred)/d(prev2)] for one scalar target output.
    Companion matrix of the implied 2nd-order linear recurrence:
        next_prev  = pred = a*prev + b*prev2 + (everything else, held fixed)
        next_prev2 = prev  (pure shift)
      => C = [[a, b], [1, 0]]
    Eigen-decomposing C tells you whether the *implied* local recurrence in
    (prev, prev2)-space is stable/decaying (|eig| < 1) or resonant/growing.
    A negative real eigenvalue is the signature of sign-alternating (period-2)
    behavior specifically, matching the observed sawtooth.
    """
    a, b = float(jac_vec[0]), float(jac_vec[1])
    companion = np.array([[a, b], [1.0, 0.0]])
    eigvals = np.linalg.eigvals(companion)
    return eigvals, companion


def run_diagnostic(run_id, model_name, scenario, region, max_rows=None):
    (model, features, targets, x_seq, cat_seq, grud_mask, grud_delta, grud_last_obs, years) = \
        load_run_and_group(run_id, model_name, scenario, region)
    model.eval()

    group_len = x_seq.shape[1]
    row_idxs = range(group_len) if max_rows is None else range(min(group_len, max_rows))

    results = {}
    for target in targets:
        prev_col = features.index(f"prev_{target}") if f"prev_{target}" in features else None
        prev2_col = features.index(f"prev2_{target}") if f"prev2_{target}" in features else None
        if prev_col is None or prev2_col is None:
            logger.warning("No lag columns found for target %s -- skipping.", target)
            continue
        target_idx = targets.index(target)

        eigvals_per_row = []
        for t in row_idxs:
            jac_vec = local_jacobian_for_target(
                model,
                x_seq[:, t, :], cat_seq[:, t, :],
                grud_mask[:, t, :], grud_delta[:, t, :], grud_last_obs[:, t, :],
                (prev_col, prev2_col), target_idx,
            )
            eigvals, _ = eigen_summary(jac_vec)
            eigvals_per_row.append(eigvals)
        results[target] = (eigvals_per_row, years[list(row_idxs)])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--region", required=True)
    args = parser.parse_args()

    results = run_diagnostic(args.run_id, args.model, args.scenario, args.region)

    print(f"\n=== {args.run_id} | {args.model} | {args.scenario} | {args.region} ===")
    print(f"{'target':30s}  {'mean max|eig|':>14s}  {'median max|eig|':>16s}  {'frac neg-real eig':>18s}")
    for target, (eig_list, _years) in results.items():
        mags = [np.max(np.abs(e)) for e in eig_list]
        neg_real_frac = np.mean([np.any(e.real < 0) for e in eig_list])
        print(f"{target:30s}  {np.mean(mags):14.3f}  {np.median(mags):16.3f}  {neg_real_frac:18.2f}")


if __name__ == "__main__":
    main()
