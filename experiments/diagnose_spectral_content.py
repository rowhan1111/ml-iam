"""
Step-0 diagnostic (no retraining, no GPU). Decomposes each ~17-step autoregressive
rollout trajectory into frequency components via FFT, separating Nyquist-bin power
(period-2 alternation -- the presumed sawtooth artifact) from low/mid-frequency
power (real trend shape, including genuine peaks/declines). A more precise
version of the existing "alternation fraction >= 0.7" heuristic used to find the
sawtooth in the first place -- and tells you whether a frequency-selective loss
could cleanly separate the artifact from real dynamics, before building one.

Reads directly from experiments/inference_for_one_region.py's already-computed
predictions.csv files (results/lstm/<run_id>/experiments/inference__<region>__C3/
predictions.csv) -- no new inference run needed.

Usage:
    python experiments/diagnose_spectral_content.py --run-id lstm_09 \
        --regions USA CHN IDN IND --models "WITCH 5.0" "IMAGE 3.0"
"""
import argparse
import os

import numpy as np
import pandas as pd

TARGETS = [
    "Primary Energy|Coal", "Primary Energy|Gas", "Primary Energy|Oil",
    "Primary Energy|Solar", "Primary Energy|Wind", "Primary Energy|Nuclear",
    "Emissions|CO2", "Emissions|CH4", "Emissions|N2O",
]


def nyquist_power_fraction(series: np.ndarray) -> float:
    """Fraction of total (non-DC) spectral power sitting in the Nyquist bin
    (the highest-frequency bin an evenly-sampled series can represent -- exactly
    the period-2 alternation frequency for a ~17-point 5-year-step trajectory)."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 4:
        return np.nan
    fft = np.fft.rfft(x)
    power = np.abs(fft) ** 2
    power = power[1:]  # drop DC bin
    if power.sum() == 0:
        return 0.0
    return float(power[-1] / power.sum())


def curvature_energy_breakdown(series: np.ndarray) -> dict:
    """Splits total second-difference ("curvature") energy -- what a raw
    second-difference penalty (the rejected lstm_11-14 mechanism) sees
    indiscriminately -- into a presumed-fake (Nyquist) share and a presumed-real
    (everything else) share."""
    x = np.asarray(series, dtype=float)
    if len(x) < 3:
        return {"total_curvature_energy": np.nan, "nyquist_power_fraction": np.nan,
                "presumed_fake_curvature_energy": np.nan, "presumed_real_curvature_energy": np.nan}
    second_diff = x[2:] - 2 * x[1:-1] + x[:-2]
    total = float(np.sum(second_diff ** 2))
    nyq_frac = nyquist_power_fraction(x)
    return {
        "total_curvature_energy": total,
        "nyquist_power_fraction": nyq_frac,
        "presumed_fake_curvature_energy": total * nyq_frac,
        "presumed_real_curvature_energy": total * (1 - nyq_frac),
    }


def load_rollout_long(run_id: str, regions: list, models: list = None) -> pd.DataFrame:
    """Reshape the existing wide predictions.csv (one pred_<target> column per
    target) into long format: one row per (Model, Region, Scenario, Target, Year)."""
    rows = []
    for region in regions:
        path = f"results/lstm/{run_id}/experiments/inference__{region}__C3/predictions.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if models:
            df = df[df["Model"].isin(models)]
        for t in TARGETS:
            col = f"pred_{t}"
            if col not in df.columns:
                continue
            sub = df[["Model", "Scenario", "Year", col]].copy()
            sub["Region"] = region
            sub["Target"] = t
            sub = sub.rename(columns={col: "Prediction"})
            rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize(rollout_df: pd.DataFrame,
              group_cols=("Model", "Region", "Scenario", "Target")) -> tuple:
    rows = []
    for keys, g in rollout_df.groupby(list(group_cols)):
        g = g.sort_values("Year")
        stats = curvature_energy_breakdown(g["Prediction"].values)
        rows.append({**dict(zip(group_cols, keys)), **stats})
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["Model", "Target"])[
        ["nyquist_power_fraction", "presumed_fake_curvature_energy", "presumed_real_curvature_energy"]
    ].mean().reset_index()
    return detail, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--regions", nargs="+", default=["USA", "CHN", "IDN", "IND"])
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    rollout_df = load_rollout_long(args.run_id, args.regions, args.models)
    if rollout_df.empty:
        print("No rollout data found -- check --run-id/--regions.")
        return
    detail, summary = summarize(rollout_df)

    pd.set_option("display.width", 140)
    print(f"\n=== {args.run_id}: mean Nyquist power fraction by (Model, Target) ===")
    pivot = summary.pivot(index="Target", columns="Model", values="nyquist_power_fraction")
    print(pivot.round(3).to_string())

    print(f"\n=== Fraction of trajectories with Nyquist power fraction > 0.5 (dominant sawtooth) ===")
    high = detail.dropna(subset=["nyquist_power_fraction"]).groupby(["Model", "Target"])[
        "nyquist_power_fraction"
    ].apply(lambda s: (s > 0.5).mean())
    print((high.unstack() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
