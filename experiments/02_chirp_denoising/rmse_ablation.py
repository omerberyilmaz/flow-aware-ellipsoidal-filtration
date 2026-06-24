#!/usr/bin/env python3
"""
rmse_ablation.py

Ablation study: denoising RMSE vs N (temporal) and K (spatial) parameters.

Three sweeps:
  1. N ablation   : K=None, N ∈ [1,2,3,5,7,10]
  2. K ablation   : N=3 fixed, K ∈ [3,5,7,11,15,21]  (+  K=None baseline)
  3. N∪K ablation : N ∈ [1,2,3,5,7,10], K = 2N+1 simultaneously

Scale is fixed from the canonical run (N=3, K=None, H1 death scale on clean signal).
Noisy signals are pre-generated once and reused across all configs.

Outputs:
  experiments/02_chirp_denoising/rmse_ablation.csv
  experiments/02_chirp_denoising/rmse_ablation.pdf

Run:
  source tda-env/bin/activate
  python experiments/02_chirp_denoising/rmse_ablation.py
"""

import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from shared.utils.data_processing import local_pca_features
from shared.filtrations.ellipsoidal import ellipsoid_filtration
from shared.filtrations.persistence import extract_h1_paper_scales
from shared.filters.topological_filters import ellipsoidal_topological_filter
from shared.utils.figstyle import OKABE_ITO, MM

OUT_DIR = Path(__file__).parent

# ── Config ────────────────────────────────────────────────────────────────────
N_SAMPLES   = 500
SNR_VALUES  = [0, 5, 10, 15, 20]
N_RUNS      = 5
SEED        = 3141

N_VALUES    = [1, 2, 3, 5, 7, 10]
K_VALUES    = [3, 5, 7, 11, 15, 21]
N_CANONICAL = 3
K_CANONICAL = None

CHOSEN_N    = 3   # highlight in plot


# ── Chirp signal ──────────────────────────────────────────────────────────────
def generate_chirp(n=500):
    t = np.linspace(0, 2, n)
    alpha = (10.0 - 1.0) / t[-1]
    theta = 2 * np.pi * (1.0 * t + 0.5 * alpha * t ** 2)
    x = 10.0 * np.cos(theta)
    y = 4.0 * np.sin(theta)
    squeeze = 1.0 - 0.9 * np.exp(-0.5 * (x / np.max(np.abs(x))) ** 2)
    return np.column_stack([x, y * squeeze])


def add_awgn(signal, snr_db, rng):
    power = np.mean(signal ** 2)
    noise = power / (10 ** (snr_db / 10))
    return signal + np.sqrt(noise) * rng.standard_normal(signal.shape)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


pts_clean = generate_chirp(N_SAMPLES)

# ── Step 1: fixed scale from canonical run ────────────────────────────────────
print("Ellipsoid filtration on clean signal (N=3, K=None) …", flush=True)
st, _, _, _, _ = ellipsoid_filtration(
    pts_clean, resolution=20, max_edge_length=5.0,
    adaptive=True, N=N_CANONICAL, K=K_CANONICAL,
)
scales  = extract_h1_paper_scales(st)
SCALE   = scales["death"]
print(f"  Fixed scale: {SCALE:.4f}", flush=True)


# ── Step 2: pre-generate noisy signals ───────────────────────────────────────
print("Pre-generating noisy signals …", flush=True)
noisy_signals = {}   # (snr, run) → (N_SAMPLES, 2)
for snr in SNR_VALUES:
    for r in range(N_RUNS):
        noisy_signals[(snr, r)] = add_awgn(
            pts_clean, snr, np.random.default_rng(SEED + r)
        )


# ── Step 3: RMSE for one config ───────────────────────────────────────────────
def _ev_list(arr):
    return [arr[i] for i in range(len(arr))]


def sweep_config(N, K, combine="union"):
    """
    Returns dict: snr → (mean_rmse, std_rmse)
    Uses Gaussian kernel and pre-generated noisy signals.
    """
    results = {}
    for snr in SNR_VALUES:
        vals = []
        for r in range(N_RUNS):
            noisy = noisy_signals[(snr, r)]
            _, _, ev, evc = local_pca_features(
                noisy, N=N, K=K, cyclic=True,
                kernel="gaussian", combine=combine,
            )
            out = ellipsoidal_topological_filter(
                noisy, _ev_list(ev), _ev_list(evc), SCALE
            )
            vals.append(rmse(out, pts_clean))
        results[snr] = (float(np.mean(vals)), float(np.std(vals)))
    return results


# ── Step 4: run sweeps ────────────────────────────────────────────────────────
print("\nSweep 1 — N ablation (K=None) …", flush=True)
sweep_N = {}
for n in N_VALUES:
    print(f"  N={n}", flush=True)
    sweep_N[n] = sweep_config(N=n, K=None)

print("\nSweep 2 — K ablation (N=3 fixed) …", flush=True)
# include K=None as baseline
sweep_K = {None: sweep_N[3]}   # reuse N=3 result
for k in K_VALUES:
    print(f"  K={k}", flush=True)
    sweep_K[k] = sweep_config(N=3, K=k, combine="union")

print("\nSweep 3 — N∪K ablation (K=2N+1) …", flush=True)
sweep_NK = {}
for n, k in zip(N_VALUES, K_VALUES):
    print(f"  N={n}, K={k}", flush=True)
    sweep_NK[(n, k)] = sweep_config(N=n, K=k, combine="union")


# ── Step 5: save CSV ──────────────────────────────────────────────────────────
rows = []
for n in N_VALUES:
    for snr in SNR_VALUES:
        m, s = sweep_N[n][snr]
        rows.append(f"N_ablation,N={n},K=None,{snr},{m:.5f},{s:.5f}")

for k in [None] + K_VALUES:
    label = "None" if k is None else str(k)
    for snr in SNR_VALUES:
        m, s = sweep_K[k][snr]
        rows.append(f"K_ablation,N=3,K={label},{snr},{m:.5f},{s:.5f}")

for n, k in zip(N_VALUES, K_VALUES):
    for snr in SNR_VALUES:
        m, s = sweep_NK[(n, k)][snr]
        rows.append(f"NK_ablation,N={n},K={k},{snr},{m:.5f},{s:.5f}")

csv_path = OUT_DIR / "rmse_ablation.csv"
with open(csv_path, "w") as f:
    f.write("sweep,config,K,snr,rmse_mean,rmse_std\n")
    f.write("\n".join(rows))
print(f"\nSaved → {csv_path}", flush=True)


# ── Step 6: plot ──────────────────────────────────────────────────────────────
snr_arr = np.array(SNR_VALUES)

GRAY    = "0.72"
GRAY_LW = 0.9
GRAY_A  = 0.55
COL_N   = OKABE_ITO["blue"]     # chosen N=3 (temporal)
COL_K   = OKABE_ITO["blue"]     # chosen K=None baseline
COL_NK  = OKABE_ITO["green"]    # chosen N=3,K=7 (spatio-temporal)
COL_REF = OKABE_ITO["blue"]     # reference line (N=3 temporal) in panels 2 & 3

def _style(chosen):
    if chosen:
        return dict(lw=2.2, ls="-", alpha=1.0, ms=4.5, zorder=4)
    return dict(lw=GRAY_LW, ls="--", alpha=GRAY_A, ms=0, zorder=2)

def _plot_with_band(ax, snr_arr, sweep_dict, key, color, **kw):
    means = np.array([sweep_dict[key][s][0] for s in SNR_VALUES])
    stds  = np.array([sweep_dict[key][s][1] for s in SNR_VALUES])
    ax.fill_between(snr_arr, means - stds, means + stds,
                    color=color, alpha=0.15, zorder=3)
    ax.plot(snr_arr, means, color=color, marker="o", **kw)

def _ax_style(ax):
    ax.grid(True, lw=0.3, alpha=0.4)
    ax.tick_params(labelsize=7)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)

with mpl.rc_context({"text.usetex": False}):
    fig, axes = plt.subplots(1, 3, figsize=(174 * MM, 65 * MM), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.18,
                        wspace=0.08)

    # Panel 1 — N ablation
    ax = axes[0]
    for n in N_VALUES:
        chosen = (n == CHOSEN_N)
        if chosen:
            continue  # draw last (on top)
        means = [sweep_N[n][s][0] for s in SNR_VALUES]
        ax.plot(snr_arr, means, color=GRAY, marker="", label=f"N={n}",
                **_style(False))
    # chosen on top with band
    _plot_with_band(ax, snr_arr, sweep_N, CHOSEN_N, COL_N,
                    label=f"N={CHOSEN_N}", **_style(True))
    ax.set_title("N ablation  (K = None)", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.set_ylabel("RMSE", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    _ax_style(ax)

    # Panel 2 — K ablation
    ax = axes[1]
    # reference: N=3, K=None temporal baseline
    ref_means = np.array([sweep_N[CHOSEN_N][s][0] for s in SNR_VALUES])
    # non-baseline K values (gray)
    for k in K_VALUES:
        means = [sweep_K[k][s][0] for s in SNR_VALUES]
        ax.plot(snr_arr, means, color=GRAY, marker="", label=f"K={k}",
                **_style(False))
    # baseline on top with band
    _plot_with_band(ax, snr_arr, sweep_K, None, COL_K,
                    label="K = None  (temporal)", **_style(True))
    ax.set_title("K ablation  (N = 3 fixed)", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    _ax_style(ax)

    # Panel 3 — N∪K ablation  +  N=3 temporal reference
    ax = axes[2]
    CHOSEN_NK = (CHOSEN_N, K_VALUES[N_VALUES.index(CHOSEN_N)])  # (3, 7)
    for n, k in zip(N_VALUES, K_VALUES):
        if (n, k) == CHOSEN_NK:
            continue
        means = [sweep_NK[(n, k)][s][0] for s in SNR_VALUES]
        ax.plot(snr_arr, means, color=GRAY, marker="", label=f"N={n},K={k}",
                **_style(False))
    # N=3 temporal reference (dashed blue)
    ax.plot(snr_arr, ref_means, color=COL_REF, lw=1.4, ls=":",
            marker="", alpha=0.70, zorder=3, label=f"N={CHOSEN_N}  (temporal ref.)")
    # chosen N∪K on top with band
    _plot_with_band(ax, snr_arr, sweep_NK, CHOSEN_NK, COL_NK,
                    label=f"N={CHOSEN_NK[0]}, K={CHOSEN_NK[1]}", **_style(True))
    ax.set_title("N∪K ablation  (K = 2N+1)", fontsize=8, pad=3)
    ax.set_xlabel("SNR (dB)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    _ax_style(ax)

    pdf_path = OUT_DIR / "rmse_ablation.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    print(f"Saved → {pdf_path}")

print("\nDone.")
