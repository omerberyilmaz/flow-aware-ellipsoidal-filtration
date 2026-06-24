#!/usr/bin/env python3
"""
rmse_ablation_plot.py

Read rmse_ablation.csv and regenerate the publication-quality figure.
Run this after rmse_ablation.py has produced the CSV.

  python experiments/02_chirp_denoising/rmse_ablation_plot.py
"""

import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))

import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from shared.utils.figstyle import OKABE_ITO, MM

OUT_DIR   = Path(__file__).parent
CSV_PATH  = OUT_DIR / "rmse_ablation.csv"

SNR_VALUES  = [0, 5, 10, 15, 20]
N_VALUES    = [1, 2, 3, 5, 7, 10]
K_VALUES    = [3, 5, 7, 11, 15, 21]
CHOSEN_N    = 3
CHOSEN_NK   = (3, 7)

# ── Load CSV ──────────────────────────────────────────────────────────────────
sweep_N  = {}
sweep_K  = {}
sweep_NK = {}

with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for row in reader:
        sweep = row["sweep"]
        snr   = int(row["snr"])
        mean  = float(row["rmse_mean"])
        std   = float(row["rmse_std"])

        if sweep == "N_ablation":
            n = int(row["config"].split("=")[1])
            sweep_N.setdefault(n, {})[snr] = (mean, std)

        elif sweep == "K_ablation":
            k_val = row["K"].split("=")[1]
            k     = None if k_val == "None" else int(k_val)
            sweep_K.setdefault(k, {})[snr] = (mean, std)

        elif sweep == "NK_ablation":
            n = int(row["config"].split("=")[1])
            k = int(row["K"].split("=")[1])
            sweep_NK.setdefault((n, k), {})[snr] = (mean, std)

print(f"Loaded {CSV_PATH.name}")

# ── Helpers ───────────────────────────────────────────────────────────────────
snr_arr = np.array(SNR_VALUES)


def _avg_rmse(dct, key):
    """AUC of RMSE curve over SNR (trapezoidal) — lower = better."""
    return np.trapezoid([dct[key][s][0] for s in SNR_VALUES], x=SNR_VALUES)


def _rank_colors(keys, dct, cmap_name):
    """
    Returns dict: key → color.
    Best performer (lowest avg RMSE) gets the darkest shade.
    """
    avgs        = {k: _avg_rmse(dct, k) for k in keys}
    sorted_keys = sorted(avgs, key=lambda k: avgs[k])   # best first
    cmap        = plt.cm.get_cmap(cmap_name)
    shades      = np.linspace(0.85, 0.30, len(keys))    # light→dark as rank improves
    return {k: cmap(v) for k, v in zip(sorted_keys, shades)}


def _band(ax, key, dct, color):
    means = np.array([dct[key][s][0] for s in SNR_VALUES])
    stds  = np.array([dct[key][s][1] for s in SNR_VALUES])
    ax.fill_between(snr_arr, means - stds, means + stds,
                    color=color, alpha=0.18, zorder=3)
    return means


def _ax_style(ax):
    ax.grid(True, lw=0.3, alpha=0.4)
    ax.tick_params(labelsize=7)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)


# ── Figure ────────────────────────────────────────────────────────────────────
with mpl.rc_context({"text.usetex": False}):
    fig, axes = plt.subplots(1, 3, figsize=(174 * MM, 65 * MM), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.18,
                        wspace=0.08)

    # ── Panel 1: N ablation ────────────────────────────────────────────────
    ax    = axes[0]
    cols  = _rank_colors(N_VALUES, sweep_N, "Blues")
    # draw worst→best so best line is on top; chosen always drawn last
    order = sorted(N_VALUES, key=lambda n: _avg_rmse(sweep_N, n), reverse=True)
    order = [n for n in order if n != CHOSEN_N] + [CHOSEN_N]
    for n in order:
        means   = np.array([sweep_N[n][s][0] for s in SNR_VALUES])
        chosen  = (n == CHOSEN_N)
        lw      = 2.2 if chosen else 1.0
        ms      = 4.5 if chosen else 0
        marker  = "o" if chosen else ""
        zorder  = 5   if chosen else 2
        if chosen:
            _band(ax, n, sweep_N, cols[n])
        ax.plot(snr_arr, means, color=cols[n], lw=lw, ls="-",
                marker=marker, ms=ms, zorder=zorder, label=f"$\\tau={n}$")
    ax.set_title(r"$\tau$ sweep", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.set_ylabel("RMSE", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    _ax_style(ax)

    # ── Panel 2: K ablation ────────────────────────────────────────────────
    ax      = axes[1]
    k_keys  = [None] + K_VALUES
    cols    = _rank_colors(k_keys, sweep_K, "Blues")
    ref_means = np.array([sweep_N[CHOSEN_N][s][0] for s in SNR_VALUES])
    order   = sorted(k_keys, key=lambda k: _avg_rmse(sweep_K, k), reverse=True)
    order   = [k for k in order if k is not None] + [None]
    for k in order:
        means   = np.array([sweep_K[k][s][0] for s in SNR_VALUES])
        chosen  = (k is None)
        lw      = 2.2 if chosen else 1.0
        ms      = 4.5 if chosen else 0
        marker  = "o" if chosen else ""
        zorder  = 5   if chosen else 2
        label   = "$k = 1$" if k is None else f"$k = {k}$"
        if chosen:
            _band(ax, k, sweep_K, cols[k])
        ax.plot(snr_arr, means, color=cols[k], lw=lw, ls="-",
                marker=marker, ms=ms, zorder=zorder, label=label)
    ax.set_title(r"$k$ sweep  ($\tau = 3$)", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    _ax_style(ax)

    # ── Panel 3: N∪K ablation + K=1 temporal reference (chosen) ───────────
    ax    = axes[2]
    nk_keys = list(zip(N_VALUES, K_VALUES))
    cols  = _rank_colors(nk_keys, sweep_NK, "Blues")
    order = sorted(nk_keys, key=lambda nk: _avg_rmse(sweep_NK, nk), reverse=True)
    for nk in order:
        n, k = nk
        means = np.array([sweep_NK[nk][s][0] for s in SNR_VALUES])
        ax.plot(snr_arr, means, color=cols[nk], lw=1.0, ls="-",
                marker="", ms=0, zorder=2, label=f"$\\tau={n}, k={k}$")
    # N=3, K=1 temporal — chosen (thick, with band)
    _band(ax, CHOSEN_N, sweep_N, OKABE_ITO["blue"])
    ax.plot(snr_arr, ref_means, color=OKABE_ITO["blue"], lw=2.2, ls="-",
            marker="o", ms=4.5, alpha=1.0, zorder=5,
            label=f"$\\tau={CHOSEN_N}, k=1$")
    ax.set_title(r"combined sweep", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    _ax_style(ax)

    pdf_path = OUT_DIR / "rmse_ablation.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    print(f"Saved → {pdf_path}")

print("Done.")
