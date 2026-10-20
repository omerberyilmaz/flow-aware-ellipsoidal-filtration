"""Experiment 06 -- chirp denoising with a different number of samples.

Re-runs the pipeline of experiments/02_chirp_denoising/experiment.ipynb with n
samples instead of 500.  All parameters expressed in samples are kept as in
Experiment 2 (tau = 3, k = 20, moving average of 20 samples, ellipsoidal grid of
20 scales in (0, 2.5]).  One call processes one (n, seed) pair over the given
SNR levels and appends the RMSE of the five filters to results/results_n<n>.csv.

usage:  python experiment.py N SEED SNR [SNR ...]
"""
import sys, os, time, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # repository root (for shared/)
from shared.filtrations.rips import rips_filtration                        # noqa: E402
from shared.filtrations.ellipsoidal import ellipsoid_filtration            # noqa: E402
from shared.filtrations.persistence import extract_h1_scale                # noqa: E402
from shared.filters.classical_filters import standard_boxcar_filter, adaptive_boxcar_filter  # noqa: E402
from shared.filters.topological_filters import (knn_topological_filter, spherical_topological_filter,  # noqa: E402
                                                ellipsoidal_topological_filter)

OUTDIR = str(HERE / "results")
RIPS_MAX, ELL_MAX, ELL_RES, PCA_N, KNN_K = 15.0, 2.5, 20, 3, 20


def chirp(n):
    t = np.linspace(0, 2, n)
    alpha = (10.0 - 1.0) / t[-1]
    th = 2 * np.pi * (1.0 * t + 0.5 * alpha * t ** 2)
    x, y = 10.0 * np.cos(th), 4.0 * np.sin(th)
    y = y * (1.0 - 0.9 * np.exp(-0.5 * (x / np.max(np.abs(x))) ** 2))
    return np.column_stack([x, y])


def awgn(sig, snr, rng):
    return sig + np.sqrt(np.mean(sig ** 2) / 10 ** (snr / 10)) * rng.standard_normal(sig.shape)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def one(n, seed, snr):
    clean = chirp(n)
    rng = np.random.default_rng(seed)
    pts = np.column_stack([awgn(clean[:, 0], snr, rng), awgn(clean[:, 1], snr, rng)])
    st_r, _ = rips_filtration(pts, max_edge_length=RIPS_MAX)
    rips_scale = extract_h1_scale(st_r) / 2.0
    st_e, _, ell_pts, ev, evc = ellipsoid_filtration(pts, resolution=ELL_RES, max_edge_length=ELL_MAX,
                                                      adaptive=True, N=PCA_N, K=None, shrinkage=False)
    ell_scale = extract_h1_scale(st_e)
    outs = {
        "Moving Average": np.column_stack([standard_boxcar_filter(pts[:, 0]), standard_boxcar_filter(pts[:, 1])]),
        "Adaptive Moving Average": np.column_stack([adaptive_boxcar_filter(pts[:, 0]), adaptive_boxcar_filter(pts[:, 1])]),
        "KNN Topological": knn_topological_filter(pts, k=KNN_K),
        "Spherical Topological": spherical_topological_filter(pts, radius=rips_scale),
        "Ellipsoidal Topological": ellipsoidal_topological_filter(ell_pts, list(ev), list(evc), scale=ell_scale),
    }
    return [dict(n=n, seed=seed, SNR=snr, Filter=k, RMSE=rmse(v, clean), RMSE_X=rmse(v[:, 0], clean[:, 0]),
                 RMSE_Y=rmse(v[:, 1], clean[:, 1]), rips_scale=rips_scale, ell_scale=ell_scale)
            for k, v in outs.items()]


if __name__ == "__main__":
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    snrs = [float(s) for s in sys.argv[3:]]
    OUT = os.path.join(OUTDIR, f"results_n{n}.csv")
    os.makedirs(OUTDIR, exist_ok=True)
    new = not os.path.exists(OUT)
    for snr in snrs:
        t0 = time.time()
        rows = one(n, seed, snr)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader(); new = False
            w.writerows(rows)
        print(f"n={n} seed={seed} SNR={snr:g}: {time.time()-t0:.0f}s  "
              + "  ".join(f"{r['Filter'].split()[0]}={r['RMSE']:.3f}" for r in rows), flush=True)
