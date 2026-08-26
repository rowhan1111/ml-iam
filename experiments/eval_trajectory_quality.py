"""Per-trajectory evaluation harness.

Row-level R2/MAE (as reported by save_metrics / performance.csv) pools every
test row together, dominated by the typical/well-represented case. This
script instead groups test predictions by (Model, Scenario, Region) --
i.e. one real IAM trajectory per group -- and computes an error summary
PER TRAJECTORY, then reports the distribution across trajectories. That's
the question row-level R2 can't answer: how often, and how badly, does the
model miss an individual scenario's actual path (rather than the pooled
average)?

Also reports whether trajectory quality correlates with "trend strength"
(the true series' total range relative to its mean) -- the individual IDN/
USA spot-checks (2026-08-25) suggested trend-extrapolation and inflection
points are the model's main individual-trajectory weakness; this checks
that hypothesis across the whole test set instead of a few examples.

Usage:
    python experiments/eval_trajectory_quality.py --run-id lstm_26
    python experiments/eval_trajectory_quality.py --run-id lstm_26 --min-points 5
"""

import argparse
import logging
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from configs.data import OUTPUT_VARIABLES, REGION_CATEGORIES
from src.data.preprocess import set_region_categories
from src.utils.utils import get_run_root
from src.utils.run_store import RunStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_predictions(run_id: str):
    path = f"{get_run_root(run_id)}/artifacts/predictions.pkl"
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["preds"], bundle["horizon_df"].reset_index(drop=True), bundle["horizon_y_true"]


def compute_trajectory_stats(preds, horizon_df, y_true, targets, min_points: int = 4):
    """One row per (Model, Scenario, Region, target) trajectory with enough real points."""
    rows = []
    group_cols = ["Model", "Scenario", "Region", "Region_Scale"]
    df = horizon_df[group_cols].copy()
    for ti, target in enumerate(targets):
        df[f"y_{target}"] = y_true[:, ti]
        df[f"p_{target}"] = preds[:, ti]

    for keys, g in df.groupby(group_cols, sort=False):
        model, scenario, region, region_scale = keys
        for target in targets:
            y = g[f"y_{target}"].values
            p = g[f"p_{target}"].values
            mask = ~np.isnan(y) & ~np.isnan(p)
            n = int(mask.sum())
            if n < min_points:
                continue
            yv, pv = y[mask], p[mask]
            abs_err = np.abs(pv - yv)
            mape = float(np.mean(abs_err / np.maximum(np.abs(yv), 1e-6)) * 100)
            # sMAPE: bounded in [0, 200%], doesn't blow up when the true value
            # is near zero (e.g. Nuclear in a country with ~0 nuclear capacity)
            # the way plain MAPE does -- use this for ranking/aggregation.
            smape = float(np.mean(abs_err / np.maximum((np.abs(pv) + np.abs(yv)) / 2, 1e-6)) * 100)
            bias = float(np.mean(pv - yv))
            y_mean = float(np.mean(yv))
            y_range = float(yv.max() - yv.min())
            # Trend strength: how much the series moves relative to its own scale --
            # a flat/near-constant series has trend_strength~0, a strongly
            # growing/declining or hump-shaped one has trend_strength >> 0.
            trend_strength = y_range / max(abs(y_mean), 1e-6)
            rows.append({
                "Model": model, "Scenario": scenario, "Region": region,
                "Region_Scale": region_scale, "target": target, "n_points": n,
                "mape": mape, "smape": smape, "bias": bias, "y_mean": y_mean,
                "trend_strength": trend_strength,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--min-points", type=int, default=4,
                         help="Minimum real (non-NaN) points required for a trajectory to be scored.")
    parser.add_argument("--worst-n", type=int, default=15,
                         help="How many worst trajectories to print per target.")
    args = parser.parse_args()

    preds, horizon_df, y_true = load_predictions(args.run_id)

    # Region is ordinal-encoded (int); decode back to names for readability.
    if "Region" in horizon_df.columns and horizon_df["Region"].dtype != object:
        if not REGION_CATEGORIES:
            store = RunStore(args.run_id)
            cache = store.load_processed_data()
            set_region_categories(cache["Region"])
        horizon_df = horizon_df.copy()
        horizon_df["Region"] = horizon_df["Region"].map(
            {i: r for i, r in enumerate(REGION_CATEGORIES)}
        ).fillna(horizon_df["Region"])

    stats = compute_trajectory_stats(preds, horizon_df, y_true, OUTPUT_VARIABLES, args.min_points)

    print(f"\n{'='*70}\n  Per-trajectory evaluation: {args.run_id}\n{'='*70}")
    print(f"  Trajectories scored (>= {args.min_points} real points): "
          f"{stats[['Model','Scenario','Region']].drop_duplicates().shape[0]}")
    print(f"  Total (trajectory, target) pairs: {len(stats)}\n")

    print(f"{'Target':<25s} {'median sMAPE':>13s} {'p75 sMAPE':>10s} {'p90 sMAPE':>10s} "
          f"{'%>50% sMAPE':>12s} {'median bias':>13s}")
    for target in OUTPUT_VARIABLES:
        sub = stats[stats["target"] == target]
        if sub.empty:
            continue
        pct_bad = (sub["smape"] > 50).mean() * 100
        print(f"{target:<25s} {sub['smape'].median():13.1f} {sub['smape'].quantile(0.75):10.1f} "
              f"{sub['smape'].quantile(0.90):10.1f} {pct_bad:11.1f}% {sub['bias'].median():13.1f}")

    # Trend-strength correlation: does trend_strength predict error?
    print(f"\n{'='*70}\n  Trend-strength vs. error (Spearman correlation, per target)\n{'='*70}")
    for target in OUTPUT_VARIABLES:
        sub = stats[stats["target"] == target]
        if len(sub) < 20:
            continue
        corr = sub["trend_strength"].corr(sub["smape"], method="spearman")
        print(f"  {target:<25s} spearman(trend_strength, smape) = {corr:6.3f}  N={len(sub)}")

    # Worst trajectories overall (pooled across targets, by smape)
    print(f"\n{'='*70}\n  Worst {args.worst_n} individual trajectories (pooled across targets)\n{'='*70}")
    worst = stats.sort_values("smape", ascending=False).head(args.worst_n)
    for _, r in worst.iterrows():
        print(f"  {r['smape']:6.1f}% sMAPE  {str(r['Model']):<20s} {str(r['Scenario']):<35s} "
              f"{str(r['Region']):<12s} {str(r['target']):<22s} n={r['n_points']} trend_strength={r['trend_strength']:.2f}")

    out_path = f"{get_run_root(args.run_id)}/experiments/trajectory_quality.csv"
    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stats.to_csv(out_path, index=False)
    print(f"\nFull per-trajectory stats saved to: {out_path}")


if __name__ == "__main__":
    main()
