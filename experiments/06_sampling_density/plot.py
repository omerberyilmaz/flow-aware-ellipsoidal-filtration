"""Experiment 06 -- summarise results/results_n*.csv and draw RMSE versus SNR for each n."""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))      # repository root (for shared/)
sys.path.insert(0, ROOT)
from shared.utils.figstyle import OKABE_ITO, MARKERS  # same style as the thesis figures

df = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(os.path.join(HERE, "results", "results_n*.csv")))])
for c in ("n", "seed", "SNR", "RMSE", "RMSE_X", "RMSE_Y", "rips_scale", "ell_scale"):
    df[c] = pd.to_numeric(df[c])
df["n"] = df["n"].astype(int)
SEEDS = [2025, 2026, 2027]                       # common to every n
d = df[df.seed.isin(SEEDS)]
filters = ["Moving Average", "Adaptive Moving Average", "KNN Topological", "Spherical Topological", "Ellipsoidal Topological"]

print("RMSE at 10 dB, mean +- std over seeds", SEEDS)
t = d[d.SNR == 10].groupby(["Filter", "n"]).RMSE.agg(["mean", "std", "count"]).round(3)
print(t.unstack("n").reindex(filters).to_string())
print("\nellipsoid: median H1 death scale at 10 dB")
print(d[(d.SNR == 10) & (d.Filter == "Ellipsoidal Topological")].groupby("n").ell_scale.median().to_string())

ns = sorted(d.n.unique())
COLORS = list(OKABE_ITO.values())                 # thesis order: filters in results_df order
sty = {f: dict(color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)]) for i, f in enumerate(filters)}


def thesis_axes(ax):
    ax.grid(True, linestyle="--", alpha=0.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


# ---- Figure 1: RMSE vs n at 10 dB, and ellipsoidal RMSE vs SNR for each n ----
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for f in filters:
    s = d[(d.SNR == 10) & (d.Filter == f)].groupby("n").RMSE.agg(["mean", "std"]).reindex(ns)
    axes[0].errorbar(ns, s["mean"], yerr=s["std"], markersize=6, linewidth=2, capsize=3, label=f, **sty[f])
axes[0].set_xticks(ns)
axes[0].set_xlabel("Number of samples n", fontsize=11); axes[0].set_ylabel("Root Mean Square Error (overall)", fontsize=11)
axes[0].set_title("SNR = 10 dB (mean ± std over 3 noise realisations)", fontsize=10)
axes[0].legend(fontsize=9, loc="best"); thesis_axes(axes[0])
e = d[d.Filter == "Ellipsoidal Topological"]
for k, n in enumerate(ns):
    s = e[e.n == n].groupby("SNR").RMSE.agg(["mean", "std"])
    axes[1].errorbar(s.index, s["mean"], yerr=s["std"], markersize=6, linewidth=2, capsize=3,
                     color=COLORS[(k + 4) % len(COLORS)], marker=MARKERS[k], label=f"n = {n}")
axes[1].set_xlabel("Signal-to-Noise Ratio (dB)", fontsize=11); axes[1].set_ylabel("Root Mean Square Error (overall)", fontsize=11)
axes[1].set_title("Ellipsoidal Topological filter", fontsize=10)
axes[1].legend(fontsize=9, loc="best"); thesis_axes(axes[1])
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"rmse_vs_n_10dB.{ext}"), dpi=200, bbox_inches="tight")

# ---- Figure 2 (ablation): RMSE vs SNR, one panel per n, five filters as in the thesis RMSE-vs-SNR figure ----
# sized for the thesis text width (about 6.3 in) so that fonts stay readable at \linewidth
plt.rcParams.update({"font.size": 8})
fig, axes = plt.subplots(1, len(ns), figsize=(6.4, 2.9), sharey=True)
axes = np.atleast_1d(axes)
for ax, n in zip(axes, ns):
    for f in filters:
        s = d[(d.n == n) & (d.Filter == f)].groupby("SNR").RMSE.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], markersize=3.5, linewidth=1.3, capsize=2, elinewidth=0.8, label=f, **sty[f])
    ax.set_title(f"n = {n}", fontsize=9)
    ax.set_xlabel("SNR (dB)", fontsize=8); ax.set_xticks([0, 5, 10, 15]); thesis_axes(ax)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("RMSE (overall)", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.09, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"rmse_vs_snr_sampling.{ext}"), dpi=300, bbox_inches="tight")
