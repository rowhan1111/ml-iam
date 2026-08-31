import json, pickle, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = sys.argv[1] if len(sys.argv) > 1 else "lstm_45"
base = f"results/lstm/{RUN}"
import glob, os
meta = json.load(open(glob.glob(f"{base}/cache/splits_*/meta.json")[0]))
rc, targets = meta["_region_categories"], meta["targets"]
d = pickle.load(open(f"{base}/artifacts/predictions.pkl", "rb"))
h = d["horizon_df"].reset_index(drop=True)
P, Y = d["preds"], d["horizon_y_true"]
h["RegionLabel"] = h["Region"].map(lambda c: rc[c] if 0 <= c < len(rc) else f"?{c}")
outdir = f"{base}/plots"; os.makedirs(outdir, exist_ok=True)

# ---------- 1. IDN actual vs predicted trajectories ----------
MODEL, SCEN = "IMAGE 3.2", "SSP2-baseline"
sel = h[(h.RegionLabel == "IDN") & (h.Model == MODEL) & (h.Scenario == SCEN)].sort_values("Year")
idx = sel.index.values
yrs = sel["Year"].values
fig, axes = plt.subplots(3, 3, figsize=(16, 11))
for k, (ax, t) in enumerate(zip(axes.ravel(), targets)):
    a, p = Y[idx, k], P[idx, k]
    ax.plot(yrs, a, "o-", color="#1f77b4", lw=2, ms=5, label="actual")
    ax.plot(yrs, p, "s--", color="#d62728", lw=2, ms=4, label="predicted")
    m = ~np.isnan(a) & ~np.isnan(p)
    sm = np.mean(200*np.abs(p[m]-a[m])/(np.abs(a[m])+np.abs(p[m])+1e-9)) if m.sum() else np.nan
    ax.set_title(f"{t}   sMAPE={sm:.1f}%", fontsize=10)
    ax.grid(alpha=.3)
    if k == 0: ax.legend(fontsize=9)
fig.suptitle(f"IDN — {MODEL} / {SCEN} ({RUN}): actual vs predicted", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, .97])
fig.savefig(f"{outdir}/idn_actual_vs_pred.png", dpi=130); plt.close(fig)

# ---------- 2. per-country / per-region divergence ----------
# global per-target scale, used to screen out targets that are degenerate
# *within a region* (e.g. Saudi nuclear: mean 0.002 PJ/yr, std 0.004). R2 there
# divides by ~0 and one such target swamps a region's average.
global_std = np.array([np.nanstd(Y[:, k]) for k in range(len(targets))])

rows = []
for lab, g in h.groupby("RegionLabel"):
    i = g.index.values
    a, p = Y[i], P[i]
    m = ~np.isnan(a) & ~np.isnan(p)
    if m.sum() < 50: continue
    r2s, smapes = [], []
    for k in range(len(targets)):
        mk = m[:, k]
        if mk.sum() < 20: continue
        ak, pk = a[mk, k], p[mk, k]
        ss = ((ak-ak.mean())**2).sum()
        # skip degenerate targets (essentially constant in this region): R2 is
        # meaningless there and a single such target swamps the average
        if ss > 0 and ak.std() > 0.001 * global_std[k]:
            r2s.append(1 - ((ak-pk)**2).sum()/ss)
        smapes.append(np.mean(200*np.abs(pk-ak)/(np.abs(ak)+np.abs(pk)+1e-9)))
    scale = ("World" if lab == "World" else "R5" if lab.startswith("R5")
             else "R6" if lab.startswith("R6") else "R10" if lab.startswith("R10") else "ISO3")
    rows.append(dict(Region=lab, Scale=scale, R2=np.mean(r2s), sMAPE=np.mean(smapes), n=int(m.sum())))
df = pd.DataFrame(rows).sort_values("R2")
df.to_csv(f"{outdir}/per_country_divergence.csv", index=False)

colors = {"World": "#333333", "R5": "#1f77b4", "R6": "#2ca02c", "R10": "#ff7f0e", "ISO3": "#d62728"}
fig, axes = plt.subplots(1, 2, figsize=(16, 10))
for ax, (col, lo) in zip(axes, [("R2", None), ("sMAPE", None)]):
    dd = df.sort_values(col, ascending=(col == "R2"))
    vals = dd[col].clip(lower=-0.5) if col == "R2" else dd[col]
    ax.barh(dd.Region, vals, color=[colors[s] for s in dd.Scale])
    ax.set_xlabel(col); ax.grid(axis="x", alpha=.3); ax.tick_params(labelsize=8)
    ov = df[col].mean(); ax.axvline(ov, color="k", ls=":", lw=1)
axes[0].set_title("per-region R² (per-target avg)")
axes[1].set_title("per-region sMAPE % (per-target avg)")
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color=c, label=s) for s, c in colors.items()], fontsize=8, loc="lower right")
fig.suptitle(f"{RUN}: divergence across individual countries vs aggregate regions", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, .97])
fig.savefig(f"{outdir}/per_country_divergence.png", dpi=130); plt.close(fig)

iso = df[df.Scale == "ISO3"]; agg = df[df.Scale != "ISO3"]
print(f"ISO3 countries n={len(iso)}  mean R2={iso.R2.mean():.4f}  mean sMAPE={iso.sMAPE.mean():.1f}%")
print(f"aggregates   n={len(agg)}  mean R2={agg.R2.mean():.4f}  mean sMAPE={agg.sMAPE.mean():.1f}%")
print("\nworst 10 by R2:"); print(df.head(10).to_string(index=False))

# per-target IDN breakdown
i = h.index[h.RegionLabel == "IDN"].values
a, p = Y[i], P[i]
tr = []
for k, t in enumerate(targets):
    mk = ~np.isnan(a[:, k]) & ~np.isnan(p[:, k])
    ak, pk = a[mk, k], p[mk, k]
    ss = ((ak-ak.mean())**2).sum()
    tr.append(dict(target=t, R2=1-((ak-pk)**2).sum()/ss if ss > 0 else np.nan,
                   sMAPE=np.mean(200*np.abs(pk-ak)/(np.abs(ak)+np.abs(pk)+1e-9)),
                   MAE=np.mean(np.abs(pk-ak)), n=int(mk.sum())))
print("\nIDN per-target:"); print(pd.DataFrame(tr).to_string(index=False))
print("\nIDN:"); print(df[df.Region == "IDN"].to_string(index=False))
