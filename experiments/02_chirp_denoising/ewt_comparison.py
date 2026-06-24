# Experiment 2 (supplementary): EWT vs Ellipsoidal Filtration Denoising
# Thesis section: 5.2
# Reproduces: figures/ewt_comparison/ (RMSE and SNR comparisons across methods)
# Runtime: ~5 min on a laptop CPU (SNR sweep 0–15 dB)

# Run: python ewt_comparison.py
# Requires ewtpy (pip install ewtpy), gudhi, numpy, matplotlib, scipy

from __future__ import annotations

import os
import sys
import pathlib

# ── Ensure repo root is on sys.path so 'shared' is importable ─────────────────
_here = pathlib.Path(__file__).resolve()
for _p in [_here] + list(_here.parents):
    if (_p / "shared").exists() and (_p / "experiments").exists():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import truncnorm
import pyewt
from shared.filtrations.ellipsoidal import ellipsoid_filtration
from shared.filtrations.persistence  import extract_h1_scale, extract_h1_midpoint
from shared.filters.topological_filters import ellipsoidal_topological_filter

# ── Output directory ──────────────────────────────────────────────────────────
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Plot style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})
C_CLEAN  = "#2E86AB"   # blue
C_NOISY  = "#E63946"   # red
C_EWT    = "#2DC653"   # green
C_ACCENT = "#F18F01"   # orange


# ═══════════════════════════════════════════════════════════════════════════════
# Signal generation  (identical to 02_chirp_denoising experiment)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_chirp_signal(n_samples: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean 2D chirp point cloud.

    Returns
    -------
    clean_signal : (n_samples, 2)
    theta        : (n_samples,) instantaneous phase
    """
    t = np.linspace(0, 2, n_samples)
    f_start, f_end = 1.0, 10.0
    alpha = (f_end - f_start) / t[-1]           # chirp rate (Hz/s)
    theta = 2 * np.pi * (f_start * t + 0.5 * alpha * t**2)

    x = 10.0 * np.cos(theta)
    y = 4.0 * np.sin(theta)

    # Gaussian squeeze: y shrinks near x = ±10
    squeeze = 1.0 - 0.9 * np.exp(-0.5 * (x / np.max(np.abs(x)))**2)
    y = y * squeeze

    return np.column_stack([x, y]), theta


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise to *signal* at the given SNR (dB)."""
    power = np.mean(signal**2)
    noise_power = power / (10 ** (snr_db / 10))
    return signal + np.sqrt(noise_power) * rng.standard_normal(signal.shape)


def generate_noisy_dataset(
    snr_values: np.ndarray,
    n_samples: int = 500,
    seed: int = 2025,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return a dict of noisy point clouds keyed by SNR (dB) and the clean signal."""
    rng = np.random.default_rng(seed)
    clean, _ = generate_chirp_signal(n_samples)
    noisy = {}
    for snr in snr_values:
        noisy_x = add_awgn(clean[:, 0], snr, rng)
        noisy_y = add_awgn(clean[:, 1], snr, rng)
        noisy[snr] = np.column_stack([noisy_x, noisy_y])
    return noisy, clean


# ═══════════════════════════════════════════════════════════════════════════════
# EWT denoising  —  Gilles' official pyewt package
#   pyewt.ewt1d   →  forward transform  (ewt1d.py)
#   pyewt.iewt1d  →  inverse transform  (ewt1d.py, uses dual_filterbank internally)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_ewt_params(n_modes: int) -> dict:
    """Build pyewt parameter dict for 1D EWT with Meyer wavelets.

    Mirrors the settings used in jegilles/Empirical-Wavelets MATLAB toolbox:
      - detect  = 'localmaxmin'  : lowest local minima between consecutive maxima
      - reg     = 'average'      : average-filter spectrum before boundary detection
      - wavname = 'meyer'        : Meyer wavelet filterbank
    """
    params = pyewt.Default_Params()
    params["log"]          = False
    params["detect"]       = "localmaxmin"
    params["N"]            = n_modes
    params["reg"]          = "average"
    params["lengthfilter"] = 10
    params["sigmafilter"]  = 5
    params["globtrend"]    = "none"
    params["wavname"]      = "meyer"
    params["Completion"]   = False
    return params


def ewt_denoise_1d(
    noisy: np.ndarray,
    n_modes: int = 8,
    threshold_rule: str = "soft",
) -> tuple[np.ndarray, list, float]:
    """Denoise a 1D signal with EWT using pyewt (Gilles' official package).

    Procedure
    ---------
    1. Forward EWT  : pyewt.ewt1d   →  list of time-domain components + filterbank
    2. Noise estimate: MAD on finest component  →  σ̂ = median(|comp[-1]|)/0.6745
    3. Threshold     : soft/hard thresholding with λ = σ̂·√(2 ln n)
                       (scaling component[0] is left unchanged)
    4. Inverse EWT  : pyewt.iewt1d  →  denoised signal
                       (applies dual filterbank internally)

    Parameters
    ----------
    noisy          : 1D noisy signal  (n,)
    n_modes        : maximum number of EWT modes (N parameter)
    threshold_rule : "soft" | "hard"

    Returns
    -------
    denoised  : (n,) reconstructed signal
    shrunk    : list of thresholded component arrays
    threshold : scalar threshold λ used
    """
    n = len(noisy)
    params = _make_ewt_params(n_modes)

    # ── Step 1: Forward EWT ──────────────────────────────────────────────────
    components, mfb, boundaries = pyewt.ewt1d(noisy, params)

    # ── Step 2: Noise estimate (MAD on finest component) ─────────────────────
    sigma_hat = np.median(np.abs(components[-1])) / 0.6745
    lam = sigma_hat * np.sqrt(2.0 * np.log(n))

    # ── Step 3: Threshold (skip component[0] = scaling function) ─────────────
    shrunk = []
    for i, mode in enumerate(components):
        if i == 0:                                       # scaling — keep intact
            shrunk.append(mode.copy())
        else:
            if threshold_rule == "soft":
                s = np.sign(mode) * np.maximum(np.abs(mode) - lam, 0.0)
            else:                                        # hard
                s = mode * (np.abs(mode) > lam)
            shrunk.append(s)

    # ── Step 4: Inverse EWT ──────────────────────────────────────────────────
    denoised = pyewt.iewt1d(shrunk, mfb, False)
    return denoised, shrunk, lam


def ewt_denoise_2d(
    noisy_cloud: np.ndarray,
    n_modes: int = 8,
    threshold_rule: str = "soft",
) -> tuple[np.ndarray, float, float]:
    """Apply EWT shrinkage denoising channel-wise to a 2D point cloud."""
    den_x, _, lam_x = ewt_denoise_1d(noisy_cloud[:, 0], n_modes, threshold_rule)
    den_y, _, lam_y = ewt_denoise_1d(noisy_cloud[:, 1], n_modes, threshold_rule)
    return np.column_stack([den_x, den_y]), lam_x, lam_y


# ═══════════════════════════════════════════════════════════════════════════════
# Ellipsoidal filtration denoising
# ═══════════════════════════════════════════════════════════════════════════════

def ellipsoidal_denoise_2d(
    noisy_cloud: np.ndarray,
    ell_max_scale: float = 2.5,
    ell_resolution: int  = 20,
    pca_n: int           = 3,
    pca_k: int | None    = None,
    shrinkage: bool      = False,
    scale_mode: str      = "death",
    scale_factor: float  = 1.0,
    adaptive: bool       = True,
    fixed_radii: tuple[float, float] | None = None,
    averaging_method: str  = "mean",
    mah_sigma: float       = 1.0,
    normalize: bool        = False,
) -> tuple[np.ndarray, float | None]:
    """Denoise a 2D point cloud with the Ellipsoidal Topological filter.

    Pipeline mirrors experiment.ipynb (02_chirp_denoising):
      1. ellipsoid_filtration  →  simplex tree + per-point PCA structure
      2. extract scale         →  α* (mode: 'death' or 'midpoint')
      3. α* × scale_factor     →  final ellipsoid scale
      4. ellipsoidal_topological_filter  →  averaged point cloud

    Parameters
    ----------
    noisy_cloud    : (N, 2) noisy point cloud
    ell_max_scale  : maximum α for ellipsoidal filtration
    ell_resolution : number of α steps in [0, ell_max_scale]
    pca_n          : temporal half-window for local PCA
    pca_k          : spatial KNN neighbours (None = temporal only)
    shrinkage      : Ledoit-Wolf shrinkage on covariance matrix
    scale_mode     : 'death'    → H1 death time (default, as in paper)
                     'midpoint' → (H1 birth + H1 death) / 2
    scale_factor   : multiplicative factor applied to the extracted scale
                     (e.g. 0.9 → slightly smaller ellipsoids)
    adaptive       : if True (default), ellipsoid shape comes from PCA eigenvalues.
                     if False, fixed_radii control the aspect ratio.
    fixed_radii    : (r_major, r_minor) used when adaptive=False.
                     e.g. (2.0, 1.0) → 2:1 fixed ratio, orientation still from PCA.
    averaging_method : 'mean'         uniform mean inside each ellipsoid (default)
                       'mahalanobis'  Gaussian-weighted mean; weight ∝
                                      exp(-0.5·d_Mahal²/σ²)
    mah_sigma      : bandwidth σ for 'mahalanobis' (1.0 = gentle, 0.5 = sharp)
    normalize      : if True, divide each channel by its std before filtration
                     and multiply back after.  Gives equal geometric weight to
                     both channels regardless of amplitude difference (X ≈ ±10,
                     Y ≈ ±4).  ell_max_scale is automatically rescaled to match
                     the normalised coordinate system.

    Returns
    -------
    denoised : (N, 2) denoised point cloud
    scale    : the final scale value used (None if no H1 found)
    """
    if normalize:
        ch_std   = noisy_cloud.std(axis=0)
        ch_std   = np.maximum(ch_std, 1e-12)
        cloud_in = noisy_cloud / ch_std
        # ell_max_scale was designed for unnormalised space; rescale it so that
        # the same number of "signal steps" are covered in normalised space.
        mean_std         = float(ch_std.mean())
        effective_scale  = ell_max_scale / mean_std
    else:
        cloud_in        = noisy_cloud
        ch_std          = None
        effective_scale = ell_max_scale

    st_ell, _, ell_pts, ell_evals, ell_evecs = ellipsoid_filtration(
        cloud_in,
        resolution      = ell_resolution,
        max_edge_length = effective_scale,
        adaptive        = adaptive,
        fixed_radii     = fixed_radii,
        N               = pca_n,
        K               = pca_k,
        shrinkage       = shrinkage,
    )

    if scale_mode == "midpoint":
        scale = extract_h1_midpoint(st_ell)
    else:                               # "death"  (default)
        scale = extract_h1_scale(st_ell)

    if scale is None or scale <= 0:
        return noisy_cloud.copy(), scale

    scale = scale * scale_factor        # apply optional shrinkage / expansion

    denoised = ellipsoidal_topological_filter(
        ell_pts,
        list(ell_evals),
        list(ell_evecs),
        scale         = scale,
        method        = averaging_method,
        mah_sigma     = mah_sigma,
        fixed_radii   = fixed_radii,
    )

    if normalize:
        denoised = denoised * ch_std   # rescale back to original units

    return denoised, scale


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_snr_out(clean: np.ndarray, denoised: np.ndarray) -> float:
    """Output SNR (dB): 10·log10(P_signal / MSE)."""
    mse = np.mean((clean - denoised) ** 2)
    if mse < 1e-15:
        return np.inf
    return 10.0 * np.log10(np.mean(clean**2) / mse)


def compute_rmse(clean: np.ndarray, denoised: np.ndarray) -> float:
    return float(np.sqrt(np.mean((clean - denoised) ** 2)))


# ═══════════════════════════════════════════════════════════════════════════════
# Main experiment
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(
    snr_range: np.ndarray | None = None,
    # EWT params
    n_modes: int = 8,
    threshold_rule: str = "soft",
    # Ellipsoidal params
    ell_max_scale: float = 2.5,
    ell_resolution: int  = 20,
    pca_n: int           = 3,
    pca_k: int | None    = None,
    shrinkage: bool      = False,
    n_samples: int = 500,
    seed: int = 2025,
) -> dict:
    """Run EWT and Ellipsoidal denoising over the full SNR range."""
    if snr_range is None:
        snr_range = np.arange(0, 16)          # 0 … 15 dB inclusive

    noisy_dataset, X_clean = generate_noisy_dataset(snr_range, n_samples, seed=seed)

    results = {
        "snr_in":          snr_range,
        "pca_n":           pca_n,
        "pca_k":           pca_k,
        # EWT
        "ewt_snr_out_x":   [], "ewt_snr_out_y":  [], "ewt_snr_out_2d": [],
        "ewt_rmse":        [], "ewt_rmse_x":      [], "ewt_rmse_y":     [],
        "lam_x":           [], "lam_y":           [],
        "ewt_denoised":    {},
        # Ellipsoidal
        "ell_snr_out_x":   [], "ell_snr_out_y":  [], "ell_snr_out_2d": [],
        "ell_rmse":        [], "ell_rmse_x":      [], "ell_rmse_y":     [],
        "ell_scale":       [],
        "ell_denoised":    {},
        # Shared
        "snr_noisy_x":     [], "snr_noisy_y":    [],
        "rmse_noisy":      [], "rmse_noisy_x":   [], "rmse_noisy_y":   [],
        "X_clean":         X_clean,
        "noisy":           noisy_dataset,
    }

    for snr in snr_range:
        X_noisy = noisy_dataset[snr]

        # ── EWT ──────────────────────────────────────────────────────────────
        X_ewt, lam_x, lam_y = ewt_denoise_2d(X_noisy, n_modes, threshold_rule)
        results["ewt_denoised"][snr] = X_ewt
        results["ewt_snr_out_x"].append(compute_snr_out(X_clean[:, 0], X_ewt[:, 0]))
        results["ewt_snr_out_y"].append(compute_snr_out(X_clean[:, 1], X_ewt[:, 1]))
        results["ewt_snr_out_2d"].append(compute_snr_out(X_clean, X_ewt))
        results["ewt_rmse"].append(compute_rmse(X_clean, X_ewt))
        results["ewt_rmse_x"].append(compute_rmse(X_clean[:, 0], X_ewt[:, 0]))
        results["ewt_rmse_y"].append(compute_rmse(X_clean[:, 1], X_ewt[:, 1]))
        results["lam_x"].append(float(lam_x))
        results["lam_y"].append(float(lam_y))

        # ── Ellipsoidal ───────────────────────────────────────────────────────
        print(f"  [ELL] SNR={snr:3d} dB — running ellipsoidal filtration ...")
        X_ell, ell_sc = ellipsoidal_denoise_2d(
            X_noisy,
            ell_max_scale  = ell_max_scale,
            ell_resolution = ell_resolution,
            pca_n          = pca_n,
            pca_k          = pca_k,
            shrinkage      = shrinkage,
        )
        results["ell_denoised"][snr] = X_ell
        results["ell_scale"].append(ell_sc)
        results["ell_snr_out_x"].append(compute_snr_out(X_clean[:, 0], X_ell[:, 0]))
        results["ell_snr_out_y"].append(compute_snr_out(X_clean[:, 1], X_ell[:, 1]))
        results["ell_snr_out_2d"].append(compute_snr_out(X_clean, X_ell))
        results["ell_rmse"].append(compute_rmse(X_clean, X_ell))
        results["ell_rmse_x"].append(compute_rmse(X_clean[:, 0], X_ell[:, 0]))
        results["ell_rmse_y"].append(compute_rmse(X_clean[:, 1], X_ell[:, 1]))

        # ── Shared ────────────────────────────────────────────────────────────
        snr_nx = compute_snr_out(X_clean[:, 0], X_noisy[:, 0])
        snr_ny = compute_snr_out(X_clean[:, 1], X_noisy[:, 1])
        results["snr_noisy_x"].append(snr_nx)
        results["snr_noisy_y"].append(snr_ny)
        results["rmse_noisy"].append(compute_rmse(X_clean, X_noisy))
        results["rmse_noisy_x"].append(compute_rmse(X_clean[:, 0], X_noisy[:, 0]))
        results["rmse_noisy_y"].append(compute_rmse(X_clean[:, 1], X_noisy[:, 1]))

        print(
            f"  SNR_in={snr:3d} dB | "
            f"EWT  → x={results['ewt_snr_out_x'][-1]:6.2f} y={results['ewt_snr_out_y'][-1]:6.2f} dB | "
            f"Ell  → x={results['ell_snr_out_x'][-1]:6.2f} y={results['ell_snr_out_y'][-1]:6.2f} dB"
        )

    for key in ("ewt_snr_out_x", "ewt_snr_out_y", "ewt_snr_out_2d", "ewt_rmse",
                "ewt_rmse_x", "ewt_rmse_y",
                "lam_x", "lam_y",
                "ell_snr_out_x", "ell_snr_out_y", "ell_snr_out_2d", "ell_rmse",
                "ell_rmse_x", "ell_rmse_y",
                "ell_scale", "snr_noisy_x", "snr_noisy_y",
                "rmse_noisy", "rmse_noisy_x", "rmse_noisy_y"):
        results[key] = np.array(results[key])

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ═══════════════════════════════════════════════════════════════════════════════

def plot_snr_comparison(res: dict) -> None:
    """Fig 1: SNR improvement for EWT vs Ellipsoidal across 0–15 dB (3 panels)."""
    snr_in = res["snr_in"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    panels = [
        # (ax, noisy_key, ewt_key, ell_key, title)
        (axes[0], "snr_noisy_x", "ewt_snr_out_x", "ell_snr_out_x", "Channel X"),
        (axes[1], "snr_noisy_y", "ewt_snr_out_y", "ell_snr_out_y", "Channel Y"),
        (axes[2], None,           "ewt_snr_out_2d","ell_snr_out_2d","2D Combined"),
    ]

    for ax, noisy_key, ewt_key, ell_key, title in panels:
        # identity line
        ax.plot(snr_in, snr_in, "k:", lw=1, label="y = x  (no gain)")

        # noisy reference (only for X / Y panels)
        if noisy_key is not None:
            ax.plot(snr_in, res[noisy_key], "o--", color=C_NOISY, lw=1.5,
                    ms=5, label="Noisy (input SNR)")

        # EWT
        ax.plot(snr_in, res[ewt_key], "s-", color=C_EWT, lw=2,
                ms=6, label="EWT denoised (pyewt, Meyer)")

        # Ellipsoidal
        ax.plot(snr_in, res[ell_key], "^-", color=C_ACCENT, lw=2,
                ms=6, label="Ellipsoidal filter")

        # shade gain regions
        ewt_gain = res[ewt_key] > snr_in
        ell_gain = res[ell_key] > snr_in
        ax.fill_between(snr_in, snr_in, res[ewt_key],
                        where=ewt_gain, alpha=0.10, color=C_EWT)
        ax.fill_between(snr_in, snr_in, res[ell_key],
                        where=ell_gain, alpha=0.10, color=C_ACCENT)

        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel("Output SNR (dB)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "EWT vs Ellipsoidal Topological Denoising — Output SNR  (0–15 dB)",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "snr_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── Shared colour / style maps for the 6 ellipsoidal variants ─────────────────
_VARIANT_STYLES: dict[str, dict] = {
    "death + mean":       {"color": "#1A5276", "ls": "-",  "marker": "o", "lw": 1.8},
    "death + median":     {"color": "#2E86C1", "ls": "--", "marker": "s", "lw": 1.6},
    "death + Mahal":      {"color": "#85C1E9", "ls": "-.", "marker": "^", "lw": 1.6},
    "midpoint + mean":    {"color": "#7D6608", "ls": "-",  "marker": "o", "lw": 1.8},
    "midpoint + median":  {"color": "#D4AC0D", "ls": "--", "marker": "s", "lw": 1.6},
    "midpoint + Mahal":   {"color": "#F7DC6F", "ls": "-.", "marker": "^", "lw": 1.6},
}

_VARIANT_CONFIGS = [
    # (label,               scale_mode,  averaging,       sigma)
    ("death + mean",        "death",     "mean",          1.0),
    ("death + median",      "death",     "median",        1.0),
    ("death + Mahal",       "death",     "mahalanobis",   1.0),
    ("midpoint + mean",     "midpoint",  "mean",          1.0),
    ("midpoint + median",   "midpoint",  "median",        1.0),
    ("midpoint + Mahal",    "midpoint",  "mahalanobis",   1.0),
]


def _collect_variants(res: dict) -> dict[str, dict]:
    """Run all 6 ellipsoidal scale×averaging variants and return RMSE arrays.

    Reuses res['ell_rmse_*'] for the matching (death + mean) combination,
    runs fresh sweeps for the remaining five.  Uses pca_n and pca_k from res.
    """
    snr_range = res["snr_in"]
    noisy     = res["noisy"]
    clean     = res["X_clean"]
    n         = res.get("pca_n", 3)
    k         = res.get("pca_k", None)

    variants: dict[str, dict] = {}
    for label, scale_mode, avg, sigma in _VARIANT_CONFIGS:
        if label == "death + mean":
            variants[label] = {
                "rmse_x":  np.asarray(res["ell_rmse_x"]),
                "rmse_y":  np.asarray(res["ell_rmse_y"]),
                "rmse_2d": np.asarray(res["ell_rmse"]),
            }
        else:
            print(f"  sweep [{label}] ...")
            d = _run_ellipsoidal_sweep(
                noisy, clean, snr_range,
                pca_n=n, pca_k=k,
                scale_mode=scale_mode,
                averaging_method=avg,
                mah_sigma=sigma,
            )
            variants[label] = {"rmse_x": d["rmse_x"],
                               "rmse_y": d["rmse_y"],
                               "rmse_2d": d["rmse_2d"]}
    return variants


def _add_param_box(fig: plt.Figure, res: dict, extra: str = "") -> None:
    """Stamp a parameter-summary box at the bottom-left of *fig*."""
    n   = res.get("pca_n", "?")
    k   = res.get("pca_k", None)
    snr = list(res["snr_in"])
    txt = (
        f"Ellipsoidal: N={n}, K={'None' if k is None else k}, "
        f"adaptive, ell_max_scale=2.5, res=20\n"
        f"EWT: pyewt Meyer, 8 modes, soft VisuShrink\n"
        f"SNR={snr} dB  ·  n_samples=500  ·  seed=2025"
    )
    if extra:
        txt += f"\n{extra}"
    fig.text(
        0.01, 0.01, txt,
        fontsize=7, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7",
                  edgecolor="#AAAAAA", alpha=0.95),
    )


def plot_rmse_n3(res: dict, variants: dict) -> None:
    """RMSE comparison — N=3, all 6 ellipsoidal variants vs EWT.

    Overwrites figures/rmse_comparison.pdf.
    """
    snr_range = res["snr_in"]
    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.subplots_adjust(bottom=0.22)

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.5, label="Noisy")
        ax.plot(snr_range, res[ewt_k], "D-", color=C_EWT, lw=2.0,
                ms=6, label="EWT (pyewt, Meyer)", zorder=5)
        for label, data in variants.items():
            st = _VARIANT_STYLES[label]
            ax.plot(snr_range, data[rmse_k],
                    linestyle=st["ls"], marker=st["marker"],
                    color=st["color"], lw=st["lw"], ms=5,
                    label=f"Ell  {label}")
        ax.set_xlabel("Input SNR (dB)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"RMSE Comparison — EWT vs Ellipsoidal (N={res.get('pca_n',3)}, K=None) "
        f"· All Scale×Averaging Variants",
        fontsize=12,
    )
    _add_param_box(fig, res)
    path = os.path.join(FIG_DIR, "rmse_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_snr_n3(res: dict, variants: dict) -> None:
    """SNR improvement comparison — N=3, best ellipsoidal variants vs EWT.

    Shows SNR_out − SNR_in for each method on X and Y channels.
    Overwrites figures/snr_comparison.pdf.
    """
    snr_range = res["snr_in"]
    X_clean   = res["X_clean"]
    pow_x     = float(np.mean(X_clean[:, 0] ** 2))
    pow_y     = float(np.mean(X_clean[:, 1] ** 2))

    def rmse_to_snr(rmse: np.ndarray, power: float) -> np.ndarray:
        return 10 * np.log10(power / np.maximum(rmse ** 2, 1e-12))

    # Select a readable subset (all 6 + EWT would be too dense)
    show = ["death + mean", "death + Mahal", "midpoint + mean", "midpoint + Mahal"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.subplots_adjust(bottom=0.22)

    for ax, (pw, rmse_k, chan) in zip(
        axes,
        [(pow_x, "rmse_x", "X"), (pow_y, "rmse_y", "Y")],
    ):
        noisy_snr = rmse_to_snr(np.asarray(res[f"rmse_noisy_{rmse_k[5:]}"]), pw)
        ax.plot(snr_range, noisy_snr - snr_range, "k:", lw=1.2, alpha=0.5, label="Noisy")

        ewt_snr = rmse_to_snr(np.asarray(res[f"ewt_rmse_{rmse_k[5:]}"]), pw)
        ax.plot(snr_range, ewt_snr - snr_range, "D-", color=C_EWT,
                lw=2.0, ms=6, label="EWT", zorder=5)

        for label in show:
            data = variants[label]
            st   = _VARIANT_STYLES[label]
            snr_out = rmse_to_snr(data[rmse_k], pw)
            ax.plot(snr_range, snr_out - snr_range,
                    linestyle=st["ls"], marker=st["marker"],
                    color=st["color"], lw=st["lw"], ms=5,
                    label=f"Ell  {label}")

        ax.axhline(0, color="gray", lw=0.8, linestyle="--", alpha=0.5)
        ax.set_xlabel("Input SNR (dB)", fontsize=9)
        ax.set_ylabel("SNR improvement  (dB)", fontsize=9)
        ax.set_title(f"Channel {chan}  — SNR_out − SNR_in", fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"SNR Improvement — EWT vs Ellipsoidal (N={res.get('pca_n',3)}, K=None)",
        fontsize=12,
    )
    _add_param_box(fig, res, extra="Shown: death/midpoint × mean/Mahal")
    path = os.path.join(FIG_DIR, "snr_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_scale_n3(res: dict, variants: dict) -> None:
    """Scale strategy comparison — death vs midpoint for each averaging method.

    3-panel (X / Y / 2D), grouped by averaging method; EWT as reference.
    Overwrites figures/scale_comparison.pdf.
    """
    snr_range = res["snr_in"]
    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    # Group: show pairs (death, midpoint) per averaging method
    pairs = [
        ("death + mean",     "midpoint + mean",    "Mean"),
        ("death + median",   "midpoint + median",  "Median"),
        ("death + Mahal",    "midpoint + Mahal",   "Mahalanobis"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.subplots_adjust(bottom=0.22)

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.5, label="Noisy")
        ax.plot(snr_range, res[ewt_k], "D-", color=C_EWT,
                lw=2.0, ms=6, label="EWT", zorder=5)

        for d_lbl, m_lbl, avg_name in pairs:
            st_d = _VARIANT_STYLES[d_lbl]
            st_m = _VARIANT_STYLES[m_lbl]
            ax.plot(snr_range, variants[d_lbl][rmse_k],
                    linestyle=st_d["ls"], marker=st_d["marker"],
                    color=st_d["color"], lw=st_d["lw"], ms=5,
                    label=f"death  · {avg_name}")
            ax.plot(snr_range, variants[m_lbl][rmse_k],
                    linestyle=st_m["ls"], marker=st_m["marker"],
                    color=st_m["color"], lw=st_m["lw"], ms=5,
                    label=f"midpoint · {avg_name}")

        ax.set_xlabel("Input SNR (dB)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Scale Strategy — death vs midpoint  ×  mean / median / Mahalanobis  "
        f"(N={res.get('pca_n',3)}, K=None)",
        fontsize=12,
    )
    _add_param_box(fig, res)
    path = os.path.join(FIG_DIR, "scale_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmse(res: dict) -> None:
    """Fig 2: RMSE — Channel X, Channel Y, 2D Combined (3-panel)."""
    snr_in = res["snr_in"]

    panels = [
        # (noisy_key, ewt_key, ell_key, y_label, title)
        ("rmse_noisy_x", "ewt_rmse_x", "ell_rmse_x", "RMSE (x)",       "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "ell_rmse_y", "RMSE (y)",       "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "ell_rmse",   "RMSE (Euclidean, 2D)", "2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, ell_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_in, res[noisy_k], "o--", color=C_NOISY,  lw=1.5,
                ms=5, label="Noisy")
        ax.plot(snr_in, res[ewt_k],   "s-",  color=C_EWT,    lw=2,
                ms=6, label="EWT (pyewt, Meyer)")
        ax.plot(snr_in, res[ell_k],   "^-",  color=C_ACCENT, lw=2,
                ms=6, label="Ellipsoidal filter")
        ax.fill_between(snr_in, res[ewt_k], res[noisy_k],
                        where=res[ewt_k] < res[noisy_k],
                        alpha=0.10, color=C_EWT)
        ax.fill_between(snr_in, res[ell_k], res[noisy_k],
                        where=res[ell_k] < res[noisy_k],
                        alpha=0.10, color=C_ACCENT)
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "RMSE Comparison: EWT vs Ellipsoidal Topological Filter  (0–15 dB)",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "rmse_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmse_vs_snr_thesis(res: dict, out_dir: str | None = None) -> None:
    """RMSE vs SNR — EWT vs Ellipsoidal, experiment-2 style.

    Saves three PDFs (one per metric), each figsize=(7, 5):
      figures/rmse_vs_snr_x.pdf
      figures/rmse_vs_snr_y.pdf
      figures/rmse_vs_snr_overall.pdf

    Visual conventions matching experiment-2 rmse_vs_snr_overall.pdf
    ─────────────────────────────────────────────────────────────────
    • Okabe-Ito colours + MARKERS list from shared/utils/figstyle.py
    • Noisy reference: thin (lw=1) dashed line, no fill  ← as requested
    • EWT / Ellipsoidal: solid lw=2 with markers (markersize=6)
    • Dashed grid (alpha=0.5), no top/right spines
    • x-label: "Signal-to-Noise Ratio (dB)"
    """
    if out_dir is None:
        out_dir = FIG_DIR
    os.makedirs(out_dir, exist_ok=True)

    snr_in = res["snr_in"]

    # Okabe-Ito palette (same as experiment 2)
    _OKI = {
        "orange":  "#E69F00",
        "skyblue": "#56B4E9",
        "green":   "#009E73",
        "yellow":  "#F0E442",
        "blue":    "#0072B2",
        "red":     "#D55E00",
        "purple":  "#CC79A7",
        "black":   "#000000",
    }
    _MRK = ["o", "s", "^", "D", "v", "P", "*"]

    panels = [
        # (noisy_key, ewt_key, ell_key, ylabel, suffix)
        ("rmse_noisy",   "ewt_rmse",   "ell_rmse",
         "Root Mean Square Error (overall)", "overall"),
        ("rmse_noisy_x", "ewt_rmse_x", "ell_rmse_x",
         "Root Mean Square Error (X)",       "x"),
        ("rmse_noisy_y", "ewt_rmse_y", "ell_rmse_y",
         "Root Mean Square Error (Y)",       "y"),
    ]

    for noisy_k, ewt_k, ell_k, ylabel, suffix in panels:
        fig, ax = plt.subplots(figsize=(7, 5))

        # Noisy reference — thin dashed, no marker fill
        ax.plot(snr_in, res[noisy_k],
                linestyle="--", linewidth=1.0,
                color=_OKI["black"], marker=_MRK[0],
                markersize=4, markerfacecolor="none",
                label="Noisy (input)")

        # EWT
        ax.plot(snr_in, res[ewt_k],
                linestyle="-", linewidth=2,
                color=_OKI["orange"], marker=_MRK[1],
                markersize=6, label="EWT")

        # Ellipsoidal Topological
        ax.plot(snr_in, res[ell_k],
                linestyle="-", linewidth=2,
                color=_OKI["blue"], marker=_MRK[2],
                markersize=6, label="Ellipsoidal Topological")

        ax.set_xlabel("Signal-to-Noise Ratio (dB)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, linestyle="--", alpha=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"rmse_vs_snr_{suffix}.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


def plot_point_clouds(res: dict, snr_showcase: list[int] | None = None) -> None:
    """Fig 3: 3-row point cloud grid — Noisy / EWT / Ellipsoidal."""
    if snr_showcase is None:
        snr_showcase = [0, 5, 10, 15]

    X_clean = res["X_clean"]
    n_show  = len(snr_showcase)

    fig, axes = plt.subplots(3, n_show, figsize=(4 * n_show, 11))

    row_labels = [
        "Noisy",
        "EWT Denoised",
        "Ellipsoidal Denoised",
    ]
    row_colors = [C_NOISY, C_EWT, C_ACCENT]

    for col, snr in enumerate(snr_showcase):
        X_noisy = res["noisy"][snr]
        X_ewt   = res["ewt_denoised"][snr]
        X_ell   = res["ell_denoised"][snr]

        data_rows = [X_noisy, X_ewt, X_ell]

        for row, (X_row, color) in enumerate(zip(data_rows, row_colors)):
            ax = axes[row, col]

            # clean reference (faint)
            ax.scatter(X_clean[:, 0], X_clean[:, 1], s=5, color=C_CLEAN,
                       alpha=0.25, linewidths=0)
            # method
            ax.scatter(X_row[:, 0], X_row[:, 1], s=6, color=color,
                       alpha=0.65, linewidths=0)

            rmse_val = compute_rmse(X_clean, X_row)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])

            if row == 0:
                ax.set_title(f"SNR = {snr} dB", fontsize=11)
            else:
                ax.set_title(f"RMSE = {rmse_val:.4f}", fontsize=9)

            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=10)

    # legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CLEAN,
               markersize=7, label="Clean (reference)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_NOISY,
               markersize=7, label="Noisy"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_EWT,
               markersize=7, label="EWT denoised (pyewt, Meyer)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ACCENT,
               markersize=7, label="Ellipsoidal filter"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "Point Cloud Denoising: EWT vs Ellipsoidal Topological Filter",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "point_cloud_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_ewt_modes(res: dict, snr_example: int = 5) -> None:
    """Fig 4: EWT mode decomposition for one SNR example (X channel)."""
    X_clean = res["X_clean"]
    X_noisy = res["noisy"][snr_example]
    noisy_x = X_noisy[:, 0]
    n = len(noisy_x)

    # ── Forward EWT via pyewt (matches ewt_denoise_1d exactly) ───────────────
    params = _make_ewt_params(n_modes=8)
    components, mfb, boundaries = pyewt.ewt1d(noisy_x, params)
    n_actual = len(components)

    # Threshold (same logic as ewt_denoise_1d)
    sigma_hat = np.median(np.abs(components[-1])) / 0.6745
    lam = sigma_hat * np.sqrt(2.0 * np.log(n))

    shrunk = []
    for i, mode in enumerate(components):
        if i == 0:
            shrunk.append(mode.copy())
        else:
            shrunk.append(
                np.sign(mode) * np.maximum(np.abs(mode) - lam, 0.0)
            )

    # Fraction of time-samples above threshold per mode (for annotation)
    norm_energies = np.array([
        np.mean(np.abs(components[i]) > lam) for i in range(n_actual)
    ])

    # ── Inverse EWT via pyewt.iewt1d ─────────────────────────────────────────
    x_den = pyewt.iewt1d(shrunk, mfb, False)

    t = np.linspace(0, 2, n)
    n_rows = n_actual + 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 2 * n_rows), sharex=True)

    # Original noisy
    axes[0].plot(t, X_clean[:, 0], color=C_CLEAN, lw=1.2, label="Clean X")
    axes[0].plot(t, noisy_x, color=C_NOISY, lw=0.8, alpha=0.7, label="Noisy X")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(
        f"EWT Mode Decomposition (pyewt, Meyer) — X channel  (SNR_in = {snr_example} dB)"
    )
    axes[0].legend(fontsize=8, loc="upper right")

    # Each mode
    for m in range(n_actual):
        ax = axes[m + 1]
        energy_pct = norm_energies[m] * 100
        ax.plot(t, components[m], color="0.75", lw=0.7, alpha=0.7)
        if m > 0:
            ax.plot(t, shrunk[m], color=C_ACCENT, lw=0.9)
        else:
            ax.plot(t, components[m], color=C_EWT, lw=0.9)
        ax.set_ylabel(f"Mode {m+1}", fontsize=8)
        label = f"{energy_pct:.0f}% above λ  {'[scaling]' if m==0 else '[shrunk]'}"
        ax.text(0.98, 0.85, label, transform=ax.transAxes,
                fontsize=7, ha="right",
                color=C_EWT if m == 0 else C_ACCENT)

    # Reconstruction via pyewt.iewt1d
    axes[-1].plot(t, X_clean[:, 0], color=C_CLEAN, lw=1.2, label="Clean X")
    axes[-1].plot(t, x_den,          color=C_EWT,   lw=1.2,
                  label="EWT denoised (pyewt, Meyer)  [iewt1d]")
    axes[-1].set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_title("Reconstructed via pyewt.iewt1d (dual filterbank synthesis)")
    axes[-1].legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"ewt_modes_snr{snr_example}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_filtered_signals(res: dict, out_dir: str | None = None) -> None:
    """Generate multi-page PDFs matching comparison_signals_{x,y}.pdf format.

    One page per SNR level (0–15 dB).  Each page has 3 stacked panels:
      (a) original (black) + noisy (amber dashed)
      (b) Ellipsoidal denoised only (dark blue)
      (c) EWT denoised only         (light blue)

    Saves
    -----
    <FIG_DIR>/filtered_signals_x.pdf
    <FIG_DIR>/filtered_signals_y.pdf
    """
    from matplotlib.backends.backend_pdf import PdfPages

    if out_dir is None:
        out_dir = FIG_DIR
    os.makedirs(out_dir, exist_ok=True)

    X_clean    = res["X_clean"]
    snr_values = res["snr_in"]
    t          = np.linspace(0, 2, len(X_clean))

    # ── colours matching the original PDFs ───────────────────────────────────
    COL_ORIG  = "black"
    COL_NOISY = "#DAA520"        # amber / golden-orange
    COL_ELL   = "#1A5276"        # dark blue
    COL_EWT   = "#5DADE2"        # light / sky blue

    channels = [
        (0, "x", "x(t)"),
        (1, "y", "y(t)"),
    ]

    for ch_idx, ch_name, ylabel in channels:
        out_path = os.path.join(out_dir, f"filtered_signals_{ch_name}.pdf")

        # ── Global y-limits: %1–%99 percentile across all SNR levels ─────────
        all_vals = [X_clean[:, ch_idx]]
        for snr in snr_values:
            all_vals.append(res["noisy"][snr][:, ch_idx])
            all_vals.append(res["ewt_denoised"][snr][:, ch_idx])
            all_vals.append(res["ell_denoised"][snr][:, ch_idx])
        all_concat = np.concatenate(all_vals)
        y_lo = float(np.percentile(all_concat, 1))
        y_hi = float(np.percentile(all_concat, 99))
        pad  = 0.05 * (y_hi - y_lo)
        y_lim = (y_lo - pad, y_hi + pad)

        with PdfPages(out_path) as pdf:
            for snr in snr_values:
                clean_ch = X_clean[:, ch_idx]
                noisy_ch = res["noisy"][snr][:, ch_idx]
                ewt_ch   = res["ewt_denoised"][snr][:, ch_idx]
                ell_ch   = res["ell_denoised"][snr][:, ch_idx]

                fig, axes = plt.subplots(
                    3, 1, figsize=(5.5, 7.0), sharex=True
                )
                fig.subplots_adjust(hspace=0.06)

                # ── (a) noisy + original ──────────────────────────────────
                axes[0].plot(t, noisy_ch, color=COL_NOISY, lw=0.7,
                             linestyle="--", alpha=0.9)
                axes[0].plot(t, clean_ch, color=COL_ORIG, lw=1.1)
                axes[0].legend(
                    [f"noisy {snr} dB", "original"],
                    fontsize=7, loc="upper right",
                    framealpha=0.6, handlelength=1.5,
                )

                # ── (b) Ellipsoidal only ──────────────────────────────────
                axes[1].plot(t, ell_ch, color=COL_ELL, lw=1.0)
                axes[1].text(0.98, 0.94, "Ellipsoidal Topological",
                             transform=axes[1].transAxes, fontsize=7.5,
                             ha="right", va="top", color=COL_ELL)

                # ── (c) EWT only ──────────────────────────────────────────
                axes[2].plot(t, ewt_ch, color=COL_EWT, lw=0.9)
                axes[2].text(0.98, 0.94, "EWT Denoised",
                             transform=axes[2].transAxes, fontsize=7.5,
                             ha="right", va="top", color=COL_EWT)

                # ── shared formatting ─────────────────────────────────────
                for label, ax in zip(["(a)", "(b)", "(c)"], axes):
                    ax.text(0.015, 0.94, label,
                            transform=ax.transAxes, fontsize=9,
                            fontweight="bold", va="top")
                    ax.set_ylabel(ylabel, fontsize=9)
                    ax.set_ylim(y_lim)          # ← fixed, same on every page
                    ax.grid(True, linestyle="--", linewidth=0.5,
                            alpha=0.45, color="gray")
                    ax.set_xlim(0, 2)
                    ax.tick_params(labelsize=8)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)

                axes[2].set_xlabel("Time (s)", fontsize=9)
                for ax in axes[:-1]:
                    ax.tick_params(labelbottom=False)

                pdf.savefig(fig, bbox_inches="tight", dpi=150)
                plt.close(fig)

        print(f"Saved: {out_path}")


def _run_ellipsoidal_sweep(
    noisy_dataset: dict,
    X_clean: np.ndarray,
    snr_range: np.ndarray,
    pca_n: int,
    ell_max_scale: float = 2.5,
    ell_resolution: int  = 20,
    pca_k: int | None    = None,
    shrinkage: bool      = False,
    scale_mode: str      = "death",
    scale_factor: float  = 1.0,
    adaptive: bool       = True,
    fixed_radii: tuple[float, float] | None = None,
    averaging_method: str  = "mean",
    mah_sigma: float       = 1.0,
    normalize: bool        = False,
) -> dict:
    """Run ellipsoidal denoising for every SNR level and return RMSE arrays.

    Used by plot_pca_n_comparison / plot_scale_comparison to avoid re-running
    the full experiment.

    Returns
    -------
    dict with keys "rmse_x", "rmse_y", "rmse_2d"  (each a 1-D np.ndarray)
    """
    rmse_x, rmse_y, rmse_2d = [], [], []
    for snr in snr_range:
        tag = f"fixed{fixed_radii[0]:.0f}:{fixed_radii[1]:.0f}" if not adaptive and fixed_radii else f"adaptive"
        print(f"  [ELL pca_n={pca_n} {tag} mode={scale_mode} ×{scale_factor}] SNR={snr:3d} dB ...")
        X_ell, _ = ellipsoidal_denoise_2d(
            noisy_dataset[snr],
            ell_max_scale    = ell_max_scale,
            ell_resolution   = ell_resolution,
            pca_n            = pca_n,
            pca_k            = pca_k,
            shrinkage        = shrinkage,
            scale_mode       = scale_mode,
            scale_factor     = scale_factor,
            adaptive         = adaptive,
            fixed_radii      = fixed_radii,
            averaging_method = averaging_method,
            mah_sigma        = mah_sigma,
            normalize        = normalize,
        )
        rmse_x.append(compute_rmse(X_clean[:, 0], X_ell[:, 0]))
        rmse_y.append(compute_rmse(X_clean[:, 1], X_ell[:, 1]))
        rmse_2d.append(compute_rmse(X_clean,      X_ell))
    return {
        "rmse_x":  np.array(rmse_x),
        "rmse_y":  np.array(rmse_y),
        "rmse_2d": np.array(rmse_2d),
    }


def _run_ellipsoidal_sweep_signals(
    noisy_dataset: dict,
    snr_range: np.ndarray,
    pca_n: int,
    ell_max_scale: float   = 2.5,
    ell_resolution: int    = 20,
    pca_k: int | None      = None,
    shrinkage: bool        = False,
    scale_mode: str        = "death",
    averaging_method: str  = "mean",
    mah_sigma: float       = 1.0,
    normalize: bool        = False,
) -> dict:
    """Run ellipsoidal denoising for every SNR level.

    Returns
    -------
    dict  {snr (int) : denoised_cloud (N, 2)}
    """
    denoised: dict[int, np.ndarray] = {}
    for snr in snr_range:
        print(f"    [signal sweep mode={scale_mode} avg={averaging_method}"
              f"{' white' if normalize else ''}] SNR={snr:3d} dB ...")
        X_ell, _ = ellipsoidal_denoise_2d(
            noisy_dataset[snr],
            ell_max_scale    = ell_max_scale,
            ell_resolution   = ell_resolution,
            pca_n            = pca_n,
            pca_k            = pca_k,
            shrinkage        = shrinkage,
            scale_mode       = scale_mode,
            averaging_method = averaging_method,
            mah_sigma        = mah_sigma,
            normalize        = normalize,
        )
        denoised[snr] = X_ell
    return denoised


def plot_filtered_signals_thesis(
    res: dict,
    out_dir: str | None = None,
    snr_showcase: list[int] | None = None,
) -> None:
    """Multi-page PDFs matching experiment-2 thesis format — death scale only.

    One PDF per channel (x, y).  Each PDF has one page per SNR level in
    snr_showcase (default: [0, 5, 10]).
    Layout: 3 rows × 1 column = 3 panels (a)–(c).

      (a) original (black) + noisy (amber dashed) — with legend
      (b) EWT denoised              (Okabe-Ito blue)
      (c) Ell  death · mean  N=3    (Okabe-Ito blue)

    No extra sweeps — uses only res["ewt_denoised"] and res["ell_denoised"].

    Style conventions identical to experiment 2
    ───────────────────────────────────────────
    • figsize  : 178 mm × 120 mm
    • x-ticks  : 0, 0.4, 0.8, 1.2, 1.6, 2.0
    • y-limits : clean-signal min/max ± 0.5×span — fixed across all panels
                 and all SNR pages (same scale everywhere)
    • panel labels (a)–(c) in top-left corner with white bbox
    • method name in top-right corner of panels (b)–(c)
    • supxlabel "Time (s)" / supylabel "x(t)" or "y(t)"
    • no top/right spines, dashed grid

    Saves
    -----
    <FIG_DIR>/filtered_signals_thesis_x.pdf
    <FIG_DIR>/filtered_signals_thesis_y.pdf
    """
    from matplotlib.backends.backend_pdf import PdfPages

    _MM = 1.0 / 25.4          # mm → inches

    if out_dir is None:
        out_dir = FIG_DIR
    os.makedirs(out_dir, exist_ok=True)

    X_clean    = res["X_clean"]
    noisy      = res["noisy"]
    t          = np.linspace(0, 2, len(X_clean))

    # pages to include; default 0 / 5 / 10 dB
    if snr_showcase is None:
        snr_showcase = [0, 5, 10]
    snr_values = [s for s in snr_showcase if s in noisy]

    # ── Okabe-Ito colours ────────────────────────────────────────────────────
    _COL_BLACK  = "#000000"
    _COL_ORANGE = "#E69F00"
    _COL_BLUE   = "#0072B2"

    style_clean    = dict(lw=1.0, color=_COL_BLACK)
    style_noisy    = dict(lw=0.6, color=_COL_ORANGE, ls="--")
    style_filtered = dict(lw=1.2, color=_COL_BLUE)

    # ── Use already-computed signals — no extra sweeps needed ────────────────
    filter_configs = [
        ("EWT",                    res["ewt_denoised"]),
        ("Ell  death · mean  N=3", res["ell_denoised"]),
    ]
    panel_labels = [f"({chr(97 + i)})" for i in range(3)]

    # ── Fixed y-limits from clean signal (same formula as experiment 2) ──────
    def _ylim(col: np.ndarray, margin: float = 0.50) -> tuple[float, float]:
        lo, hi = float(col.min()), float(col.max())
        span   = hi - lo
        return lo - margin * span, hi + margin * span

    # ── Generate one PDF per channel ─────────────────────────────────────────
    for dim, ch_name, ylabel in [(0, "x", "x(t)"), (1, "y", "y(t)")]:
        ylo, yhi = _ylim(X_clean[:, dim])
        out_path = os.path.join(out_dir, f"filtered_signals_thesis_{ch_name}.pdf")

        with PdfPages(out_path) as pdf:
            for snr in snr_values:
                fig, axes = plt.subplots(
                    3, 1, figsize=(178 * _MM, 120 * _MM), sharex=True
                )

                for ax in axes:
                    ax.set_xticks([0, 0.4, 0.8, 1.2, 1.6, 2.0])

                # (a) original + noisy
                axes[0].plot(t, X_clean[:, dim], **style_clean, label="original")
                axes[0].plot(t, noisy[snr][:, dim], **style_noisy,
                             label=f"noisy {snr} dB")
                axes[0].set_ylim(ylo, yhi)
                axes[0].legend(fontsize=7, loc="upper right")

                # (b)–(c) filtered panels
                for i, (name, sig_dict) in enumerate(filter_configs):
                    ax = axes[i + 1]
                    ax.plot(t, sig_dict[snr][:, dim], **style_filtered)
                    ax.set_ylim(ylo, yhi)

                # panel labels (a)–(c) in top-left corner
                for j, ax in enumerate(axes):
                    ax.text(0.03, 0.97, panel_labels[j],
                            transform=ax.transAxes, fontsize=8,
                            va="top", ha="left",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                      ec="0.7", alpha=0.92))
                    ax.tick_params(labelsize=7, length=2)
                    for side in ("top", "right"):
                        ax.spines[side].set_visible(False)
                    ax.grid(True, linestyle="--", lw=0.4, alpha=0.6)

                axes[-1].set_xlabel("Time (s)", fontsize=9)
                fig.supylabel(ylabel, fontsize=9)
                plt.tight_layout()
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

        print(f"Saved: {out_path}")


def plot_whitening_comparison(res: dict) -> None:
    """Effect of per-channel normalisation (whitening) on ellipsoidal denoising.

    Compares 4 variants across X / Y / 2D RMSE:
      - EWT                          (reference, from res)
      - Ell  death  · mean  raw      (from res, no normalise)
      - Ell  death  · mean  white    (fresh sweep, normalize=True)
      - Ell  midpt  · mean  white    (fresh sweep, normalize=True)

    Saves figures/whitening_comparison.pdf.
    """
    snr_range = res["snr_in"]
    noisy     = res["noisy"]
    clean     = res["X_clean"]
    n         = res.get("pca_n", 3)

    print("  sweep [death · mean · whitened] ...")
    death_white = _run_ellipsoidal_sweep(
        noisy, clean, snr_range, pca_n=n,
        scale_mode="death", averaging_method="mean", normalize=True,
    )
    print("  sweep [midpoint · mean · whitened] ...")
    mid_white = _run_ellipsoidal_sweep(
        noisy, clean, snr_range, pca_n=n,
        scale_mode="midpoint", averaging_method="mean", normalize=True,
    )

    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "ell_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "ell_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "ell_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    C_RAW_D  = "#1A5276"   # dark blue   — raw death+mean
    C_WHT_D  = "#2ECC71"   # green       — whitened death+mean
    C_WHT_M  = "#27AE60"   # dark green  — whitened midpoint+mean

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.subplots_adjust(bottom=0.24)

    for ax, (noisy_k, ewt_k, ell_raw_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k],    "k:",  lw=1.2, alpha=0.5, label="Noisy")
        ax.plot(snr_range, res[ewt_k],      "D-",  color=C_EWT,   lw=2.2, ms=6,
                label="EWT (pyewt, Meyer, N=8)", zorder=5)
        ax.plot(snr_range, res[ell_raw_k],  "o-",  color=C_RAW_D, lw=1.8, ms=5,
                label=f"Ell  death · mean  (raw,      N={n})")
        ax.plot(snr_range, death_white[rmse_k], "s-",  color=C_WHT_D, lw=1.8, ms=5,
                label=f"Ell  death · mean  (whitened, N={n})")
        ax.plot(snr_range, mid_white[rmse_k],   "^--", color=C_WHT_M, lw=1.8, ms=5,
                label=f"Ell  midpt · mean  (whitened, N={n})")

        ax.set_xlabel("Input SNR (dB)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Effect of Per-Channel Whitening on Ellipsoidal Denoising  (N={n}, K=None)",
        fontsize=12,
    )
    _add_param_box(
        fig, res,
        extra=(
            "Whitening: X_w = X / std(X),  Y_w = Y / std(Y)  →  filtration  →  rescale\n"
            f"ell_max_scale auto-rescaled by mean channel std"
        ),
    )
    path = os.path.join(FIG_DIR, "whitening_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_peak_stability(
    res: dict,
    snr_showcase: list[int] | None = None,
) -> None:
    """X channel: positive peak amplitude stability across methods.

    Clean X = 10·cos(θ) → all positive peaks should be exactly 10.
    Denoising that distorts the amplitude envelope will produce peaks
    that deviate from 10 and / or vary over time.

    Layout
    ------
    • Upper panels (one per SNR in snr_showcase): scatter of peak amplitudes
      vs time — a flat line at 10 means perfect stability.
    • Lower panel: std(peak amplitudes) vs SNR for every SNR level —
      lower std  =  more stable amplitude.

    Saves: figures/peak_stability_x.pdf
    """
    from scipy.signal import find_peaks

    if snr_showcase is None:
        snr_showcase = [0, 5, 10, 15]

    X_clean   = res["X_clean"]
    snr_range = res["snr_in"]
    t         = np.linspace(0, 2, len(X_clean))
    clean_x   = X_clean[:, 0]

    # ── peak detection helper ─────────────────────────────────────────────────
    def get_peaks(sig, height=3.0, distance=10):
        idx, _ = find_peaks(sig, height=height, distance=distance)
        return idx

    # ── pre-compute peak stds for every SNR (summary panel) ──────────────────
    ewt_peak_stds = []
    ell_peak_stds = []
    for snr in snr_range:
        ewt_x = res["ewt_denoised"][snr][:, 0]
        ell_x = res["ell_denoised"][snr][:, 0]
        ep = get_peaks(ewt_x)
        lp = get_peaks(ell_x)
        ewt_peak_stds.append(float(np.std(ewt_x[ep])) if len(ep) > 1 else np.nan)
        ell_peak_stds.append(float(np.std(ell_x[lp])) if len(lp) > 1 else np.nan)
    ewt_peak_stds = np.array(ewt_peak_stds)
    ell_peak_stds = np.array(ell_peak_stds)

    # ── figure ────────────────────────────────────────────────────────────────
    n_show = len(snr_showcase)
    fig, axes = plt.subplots(n_show + 1, 1, figsize=(12, 3 * (n_show + 1)))
    fig.subplots_adjust(hspace=0.45)

    for row, snr in enumerate(snr_showcase):
        ax = axes[row]
        ewt_x = res["ewt_denoised"][snr][:, 0]
        ell_x = res["ell_denoised"][snr][:, 0]

        ep = get_peaks(ewt_x)
        lp = get_peaks(ell_x)

        ewt_std = np.std(ewt_x[ep]) if len(ep) > 1 else 0.0
        ell_std = np.std(ell_x[lp]) if len(lp) > 1 else 0.0

        # True amplitude reference
        ax.axhline(10, color="k", lw=1.0, linestyle="--",
                   alpha=0.5, label="True amplitude (10)")

        # Peak scatter
        ax.scatter(t[ep], ewt_x[ep], color=C_EWT,    s=18, alpha=0.85, zorder=3,
                   label=f"EWT  (std = {ewt_std:.3f})")
        ax.scatter(t[lp], ell_x[lp], color=C_ACCENT,  s=18, alpha=0.85, zorder=3,
                   label=f"Ellipsoidal  (std = {ell_std:.3f})")

        ax.set_title(f"SNR = {snr} dB", fontsize=10)
        ax.set_ylabel("Peak amplitude", fontsize=9)
        ax.set_ylim(4, 14)
        ax.set_xlim(0, 2)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row < n_show - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time (s)", fontsize=9)

    # ── summary: std(peak amplitudes) vs SNR ─────────────────────────────────
    ax_s = axes[-1]
    ax_s.plot(snr_range, ewt_peak_stds, "s-", color=C_EWT,    lw=2, ms=6,
              label="EWT")
    ax_s.plot(snr_range, ell_peak_stds, "^-", color=C_ACCENT, lw=2, ms=6,
              label="Ellipsoidal")
    ax_s.set_xlabel("Input SNR (dB)", fontsize=9)
    ax_s.set_ylabel("std(peak amplitudes)", fontsize=9)
    ax_s.set_title("Peak Amplitude Instability  (lower = more stable)", fontsize=10)
    ax_s.legend(fontsize=9)
    ax_s.grid(True, alpha=0.3)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    fig.suptitle(
        "X Channel Peak Amplitude Stability: EWT vs Ellipsoidal",
        fontsize=13,
    )
    path = os.path.join(FIG_DIR, "peak_stability_x.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_pca_n_comparison(
    res: dict,
    pca_ns: tuple[int, ...] = (1, 2, 3),
) -> None:
    """Fig: Ellipsoidal RMSE sensitivity to pca_n (3-panel: X, Y, 2D).

    For the pca_n that was used in *res*, the already-computed RMSE arrays
    are reused.  Fresh ellipsoidal sweeps are run for the remaining values.

    Saves: figures/pca_n_comparison.pdf
    """
    snr_range     = res["snr_in"]
    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    main_pca_n    = res.get("pca_n", None)

    # ── Collect per-pca_n RMSE (reuse main run where possible) ───────────────
    ell_data: dict[int, dict] = {}
    for n in pca_ns:
        if n == main_pca_n:
            ell_data[n] = {
                "rmse_x":  res["ell_rmse_x"],
                "rmse_y":  res["ell_rmse_y"],
                "rmse_2d": res["ell_rmse"],
            }
        else:
            print(f"\nRunning ellipsoidal sweep for pca_n={n} ...")
            ell_data[n] = _run_ellipsoidal_sweep(
                noisy_dataset, X_clean, snr_range, pca_n=n
            )

    # ── Plot ──────────────────────────────────────────────────────────────────
    pca_colours = {1: "#E74C3C", 2: "#F39C12", 3: "#27AE60"}   # red, orange, green
    pca_markers = {1: "s--",     2: "^-",      3: "o-"}

    panels = [
        # (noisy_key, ewt_key, rmse_key, ylabel, title)
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x", "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y", "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d","RMSE (Euclidean, 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        # noisy reference
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.6, label="Noisy")

        # EWT reference (independent of pca_n)
        ax.plot(snr_range, res[ewt_k], "D-", color=C_EWT, lw=1.8,
                ms=5, label="EWT (pyewt, Meyer)", zorder=4)

        # Ellipsoidal lines, one per pca_n
        for n in pca_ns:
            ax.plot(snr_range, ell_data[n][rmse_k],
                    pca_markers[n], color=pca_colours[n], lw=1.8,
                    ms=5, label=f"Ellipsoidal  pca_n={n}")

        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Ellipsoidal Filter: pca_n Sensitivity  (pca_n = 1 / 2 / 3)",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "pca_n_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_knn_comparison(
    res: dict,
    param_sets: list[tuple[int, int | None]] | None = None,
) -> None:
    """Compare ellipsoidal RMSE for different (pca_n, pca_k) combinations.

    Runs a fresh ellipsoidal sweep for every (N, K) pair that differs from
    the one already in *res*.  The matching pair is reused at no extra cost.

    Default param_sets
    ------------------
    (N=2, K=None)  — baseline (temporal only)
    (N=2, K=3)     — small spatial addition
    (N=2, K=5)     — moderate spatial addition
    (N=3, K=3)     — wider temporal + small spatial
    (N=3, K=None)  — wider temporal only

    Saves: figures/knn_comparison.pdf
    """
    if param_sets is None:
        param_sets = [(2, None), (2, 3), (2, 5), (3, 3), (3, None)]

    snr_range     = res["snr_in"]
    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    main_n        = res.get("pca_n", None)
    main_k        = res.get("pca_k", None)

    # ── Collect RMSE per (N, K) ───────────────────────────────────────────────
    ell_data: dict[str, dict] = {}
    for (n, k) in param_sets:
        label = f"N={n}  K={'–' if k is None else k}"
        if n == main_n and k == main_k:
            ell_data[label] = {
                "rmse_x":  res["ell_rmse_x"],
                "rmse_y":  res["ell_rmse_y"],
                "rmse_2d": res["ell_rmse"],
            }
        else:
            print(f"\nEllipsoidal sweep  pca_n={n}  pca_k={k} ...")
            ell_data[label] = _run_ellipsoidal_sweep(
                noisy_dataset, X_clean, snr_range, pca_n=n, pca_k=k
            )

    # ── Plot ──────────────────────────────────────────────────────────────────
    palette = ["#2980B9", "#E74C3C", "#27AE60", "#8E44AD", "#F39C12"]
    markers = ["o-", "s--", "^-", "D-", "v-"]

    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",       "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",       "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Eucl. 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.55, label="Noisy")
        ax.plot(snr_range, res[ewt_k],   "D-", color=C_EWT, lw=1.8,
                ms=5, label="EWT (pyewt, Meyer)", zorder=4)

        for (label, data), color, marker in zip(
            ell_data.items(), palette, markers
        ):
            ax.plot(snr_range, data[rmse_k], marker, color=color,
                    lw=1.6, ms=5, label=f"Ell  {label}")

        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Ellipsoidal Filter: (pca_n, pca_k) Sensitivity  [N = temporal window,  K = spatial KNN]",
        fontsize=12,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "knn_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_scale_comparison(res: dict) -> None:
    """Fig: Ellipsoidal RMSE for three H1-scale strategies (3-panel: X, Y, 2D).

    Strategies compared
    -------------------
    • death × 1.0  — full H1 death scale (default, as in paper)
    • death × 0.9  — 10 % shrinkage: smaller ellipsoids, less over-smoothing
    • midpoint     — (birth + death) / 2: conservative, avoids over-reach

    The 'death × 1.0' curve is reused from *res* (no extra computation).
    The other two require fresh ellipsoidal sweeps over snr_range.

    Saves: figures/scale_comparison.pdf
    """
    snr_range     = res["snr_in"]
    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    main_n        = res.get("pca_n", 2)
    main_k        = res.get("pca_k", None)

    # ── Scale strategies to compare ───────────────────────────────────────────
    strategies = [
        # (label,             scale_mode,  scale_factor, reuse_from_res)
        ("death × 1.0",       "death",      1.0,          True),
        ("death × 0.9",       "death",      0.9,          False),
        ("midpoint",          "midpoint",   1.0,          False),
    ]

    colours = ["#2980B9", "#E74C3C", "#27AE60"]   # blue, red, green
    markers = ["o-", "s--", "^-"]

    ell_data: dict[str, dict] = {}
    for label, mode, factor, reuse in strategies:
        if reuse:
            ell_data[label] = {
                "rmse_x":  res["ell_rmse_x"],
                "rmse_y":  res["ell_rmse_y"],
                "rmse_2d": res["ell_rmse"],
            }
        else:
            print(f"\nEllipsoidal sweep  scale_mode={mode}  factor={factor} ...")
            ell_data[label] = _run_ellipsoidal_sweep(
                noisy_dataset, X_clean, snr_range,
                pca_n        = main_n,
                pca_k        = main_k,
                scale_mode   = mode,
                scale_factor = factor,
            )

    # ── Plot ──────────────────────────────────────────────────────────────────
    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.55, label="Noisy")
        ax.plot(snr_range, res[ewt_k],   "D-", color=C_EWT, lw=1.8,
                ms=5, label="EWT (pyewt, Meyer)", zorder=4)

        for (label, _, _, _), color, marker in zip(strategies, colours, markers):
            ax.plot(snr_range, ell_data[label][rmse_k], marker,
                    color=color, lw=1.8, ms=5, label=f"Ell  {label}")

        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Ellipsoidal Filter: H1 Scale Strategy  (death×1.0 / death×0.9 / midpoint)",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "scale_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_adaptive_vs_fixed(
    res: dict,
    fixed_ratios: list[tuple[float, float]] | None = None,
) -> None:
    """Fig: Adaptive (eigenvalue-based) vs fixed-ratio ellipsoids — RMSE comparison.

    For each fixed-ratio variant, the ellipsoid *orientation* still comes from
    local PCA but the *shape* (aspect ratio) is forced to r_major:r_minor.
    The adaptive baseline is reused from *res* (no extra computation).

    Default fixed_ratios
    --------------------
    (2.0, 1.0)  → 2:1 aspect ratio
    (3.0, 1.0)  → 3:1 (legacy default in shared/filtrations/ellipsoidal.py)
    (5.0, 1.0)  → 5:1

    Saves: figures/adaptive_vs_fixed.pdf
    """
    if fixed_ratios is None:
        fixed_ratios = [(2.0, 1.0), (3.0, 1.0), (5.0, 1.0)]

    snr_range     = res["snr_in"]
    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    main_n        = res.get("pca_n", 2)
    main_k        = res.get("pca_k", None)

    # ── Adaptive baseline (reuse from main run) ───────────────────────────────
    variants: dict[str, dict] = {
        "Adaptive (PCA eigenvalues)": {
            "rmse_x":  res["ell_rmse_x"],
            "rmse_y":  res["ell_rmse_y"],
            "rmse_2d": res["ell_rmse"],
        }
    }

    # ── Fixed-ratio variants (fresh sweeps) ───────────────────────────────────
    for (r_maj, r_min) in fixed_ratios:
        label = f"Fixed  {r_maj:.0f}:{r_min:.0f}"
        print(f"\nEllipsoidal sweep  {label} ...")
        variants[label] = _run_ellipsoidal_sweep(
            noisy_dataset, X_clean, snr_range,
            pca_n        = main_n,
            pca_k        = main_k,
            adaptive     = False,
            fixed_radii  = (r_maj, r_min),
        )

    # ── Plot ──────────────────────────────────────────────────────────────────
    palette = ["#2980B9", "#E74C3C", "#F39C12", "#27AE60"]
    markers = ["o-", "s--", "^-", "D-"]

    panels = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:", lw=1.2, alpha=0.55, label="Noisy")
        ax.plot(snr_range, res[ewt_k],   "D-", color=C_EWT, lw=1.8,
                ms=5, label="EWT (pyewt, Meyer)", zorder=4)

        for (label, data), color, marker in zip(
            variants.items(), palette, markers
        ):
            ax.plot(snr_range, data[rmse_k], marker,
                    color=color, lw=1.8, ms=5, label=f"Ell  {label}")

        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Ellipsoidal Filter: Adaptive (PCA eigenvalues) vs Fixed-Ratio Radii",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "adaptive_vs_fixed.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_mahalanobis_comparison(res: dict) -> None:
    """Fig: Plain mean vs Mahalanobis-weighted averaging inside ellipsoids.

    Four ellipsoidal variants are compared against EWT and the noisy baseline:

      1. Adaptive radii + plain mean          (reused from res — free)
      2. Adaptive radii + Mahalanobis σ=1.0
      3. Fixed 2:1     + plain mean           (reused from adaptive_vs_fixed run)
      4. Fixed 2:1     + Mahalanobis σ=1.0

    Saves: figures/mahalanobis_comparison.pdf
    """
    snr_range     = res["snr_in"]
    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    main_n        = res.get("pca_n", 2)
    main_k        = res.get("pca_k", None)

    variants: dict[str, dict] = {
        "Adaptive + mean": {
            "rmse_x":  res["ell_rmse_x"],
            "rmse_y":  res["ell_rmse_y"],
            "rmse_2d": res["ell_rmse"],
        }
    }

    configs = [
        # (label,                     adaptive, fixed_radii,    method,        sigma)
        ("Adaptive + Mahal σ=1.0",   True,     None,           "mahalanobis", 1.0),
        ("Fixed 2:1 + mean",         False,    (2.0, 1.0),     "mean",        1.0),
        ("Fixed 2:1 + Mahal σ=1.0",  False,    (2.0, 1.0),     "mahalanobis", 1.0),
    ]

    for label, adap, fr, method, sigma in configs:
        print(f"\nEllipsoidal sweep  [{label}] ...")
        variants[label] = _run_ellipsoidal_sweep(
            noisy_dataset, X_clean, snr_range,
            pca_n            = main_n,
            pca_k            = main_k,
            adaptive         = adap,
            fixed_radii      = fr,
            averaging_method = method,
            mah_sigma        = sigma,
        )

    # ── Plot ──────────────────────────────────────────────────────────────────
    palette = ["#2980B9", "#E74C3C", "#F39C12", "#27AE60"]
    markers = ["o-", "s--", "^-", "D-"]
    panels  = [
        ("rmse_noisy_x", "ewt_rmse_x", "rmse_x",  "RMSE (x)",            "Channel X"),
        ("rmse_noisy_y", "ewt_rmse_y", "rmse_y",  "RMSE (y)",            "Channel Y"),
        ("rmse_noisy",   "ewt_rmse",   "rmse_2d", "RMSE (Euclidean, 2D)","2D Combined"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (noisy_k, ewt_k, rmse_k, ylabel, title) in zip(axes, panels):
        ax.plot(snr_range, res[noisy_k], "k:",  lw=1.2, alpha=0.55, label="Noisy")
        ax.plot(snr_range, res[ewt_k],   "D-",  color=C_EWT, lw=1.8,
                ms=5, label="EWT (pyewt, Meyer)", zorder=4)
        for (label, data), color, marker in zip(variants.items(), palette, markers):
            ax.plot(snr_range, data[rmse_k], marker,
                    color=color, lw=1.8, ms=5, label=f"Ell  {label}")
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Ellipsoidal Filter: Uniform Mean vs Mahalanobis-Weighted Averaging",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "mahalanobis_comparison.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_ellipsoid_visualisation(
    res: dict,
    snr_levels: list[int] | None = None,
    pca_n: int = 3,
    seg_start: int = 200,
    seg_stop: int = 300,
) -> None:
    """Multi-page PDF: one page per SNR — ellipsoids drawn at H1 death scale.

    Each point in *segment* gets an ellipse whose shape comes from the local
    temporal-PCA covariance (N=pca_n, K=None) scaled to α* (H1 death scale).
    Ellipses are coloured by eccentricity (λ₁/λ₂): circular ≈ isotropic,
    high-eccentricity ≈ strongly elongated along the tangent direction.

    Layout (one matplotlib figure = one PDF page)
    ─────────────────────────────────────────────
    Single axes showing:
      • full clean signal  (thin light-gray background reference)
      • noisy segment points  (gray scatter)
      • ellipse for each segment point  (colour = eccentricity, scale = α*)

    Parameters
    ----------
    res        : results dict from run_experiment (provides noisy/clean data)
    snr_levels : SNR values to visualise; defaults to [0, 5, 10, 15]
    pca_n      : temporal half-window  (N=3 → 7-point neighbourhood)
    seg_start  : first index of the 100-point segment to draw
    seg_stop   : last  index (exclusive)

    Saves
    -----
    figures/ellipsoid_visualisation.pdf
    """
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    import matplotlib.cm as cm

    if snr_levels is None:
        snr_levels = [0, 5, 10, 15]

    noisy_dataset = res["noisy"]
    X_clean       = res["X_clean"]
    idx           = np.arange(seg_start, seg_stop)

    # Parametric angles for drawing ellipses
    n_ellipse_pts = 80 if (seg_stop - seg_start) > 200 else 200
    t_ell  = np.linspace(0, 2 * np.pi, n_ellipse_pts)
    cos_e  = np.cos(t_ell)
    sin_e  = np.sin(t_ell)

    out_path = os.path.join(FIG_DIR, "ellipsoid_visualisation.pdf")

    with PdfPages(out_path) as pdf:
        for snr in snr_levels:
            print(f"  [ellipsoid viz] SNR = {snr:3d} dB  N = {pca_n} ...")
            X_noisy = noisy_dataset[snr]

            # ── (1) Ellipsoid filtration: N=pca_n, K=None (temporal only) ───
            st_ell, _, ell_pts, ell_evals, ell_evecs = ellipsoid_filtration(
                X_noisy,
                resolution      = 20,
                max_edge_length = 2.5,
                adaptive        = True,
                N               = pca_n,
                K               = None,
                shrinkage       = False,
            )

            # ── (2) H1 death scale ──────────────────────────────────────────
            alpha_star = extract_h1_scale(st_ell)
            if alpha_star is None or alpha_star <= 0:
                alpha_star = 1.0
                print(f"    WARNING: no H1 feature found — using α* = 1.0")

            # ── (3) Slice segment ───────────────────────────────────────────
            pts_seg   = ell_pts  [idx]   # (100, 2)  PCA neighbourhood centres
            evals_seg = ell_evals[idx]   # (100, 2)  [λ₁, λ₂] descending
            evecs_seg = ell_evecs[idx]   # (100, 2, 2) columns = eigenvectors
            noisy_seg = X_noisy  [idx]   # (100, 2)

            # ── (4) Eccentricity: λ₁/λ₂  (≥ 1; near 1 → round) ────────────
            ecc  = evals_seg[:, 0] / np.maximum(evals_seg[:, 1], 1e-12)
            ecc  = np.clip(ecc, 1.0, None)

            ecc_p5  = float(np.percentile(ecc, 5))
            ecc_p95 = float(np.percentile(ecc, 95))
            norm    = Normalize(vmin=ecc_p5, vmax=ecc_p95)
            cmap    = cm.plasma

            # ── (5) Figure ──────────────────────────────────────────────────
            fig, ax = plt.subplots(figsize=(16, 6))

            # Background: full clean signal
            ax.plot(
                X_clean[:, 0], X_clean[:, 1],
                color="#D0D0D0", lw=0.8, zorder=1,
                label="Clean signal (full)",
            )

            # Noisy segment scatter
            ax.scatter(
                noisy_seg[:, 0], noisy_seg[:, 1],
                s=12, color="#606060", alpha=0.6, zorder=2,
                label=f"Noisy segment  [{seg_start}:{seg_stop}]",
            )

            # PCA centres of segment
            ax.scatter(
                pts_seg[:, 0], pts_seg[:, 1],
                s=6, color="#000000", alpha=0.4, zorder=3,
                label="PCA neighbourhood centres",
            )

            # Ellipses
            for j in range(len(idx)):
                centre = pts_seg[j]
                lam    = evals_seg[j]       # [λ₁, λ₂]
                V      = evecs_seg[j]       # (2,2), columns = eigenvectors

                a = alpha_star * np.sqrt(max(lam[0], 0.0))  # major semi-axis
                b = alpha_star * np.sqrt(max(lam[1], 0.0))  # minor semi-axis

                # p(θ) = centre + V @ [a·cos θ, b·sin θ]
                local = np.array([a * cos_e, b * sin_e])    # (2, 300)
                world = V @ local                            # (2, 300)

                colour = cmap(norm(ecc[j]))
                ax.plot(
                    centre[0] + world[0],
                    centre[1] + world[1],
                    color=colour, lw=0.7, alpha=0.70, zorder=4,
                )

            # Colourbar
            sm = ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.015)
            cbar.set_label("Eccentricity  λ₁ / λ₂\n(1 = round,  high = elongated)",
                           fontsize=9)

            ax.set_xlabel("x(t)", fontsize=11)
            ax.set_ylabel("y(t)", fontsize=11)
            ax.legend(fontsize=8, loc="upper right")
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.20, linestyle="--", linewidth=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_title(
                f"Ellipsoidal Filtration — SNR = {snr} dB  |  "
                f"α* = {alpha_star:.3f}  |  N = {pca_n}  (K = None)  |  "
                f"Segment [{seg_start} : {seg_stop}]",
                fontsize=12,
            )

            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight", dpi=150)
            plt.close(fig)

            print(
                f"    → α* = {alpha_star:.4f}   "
                f"ecc ∈ [{ecc.min():.1f}, {ecc.max():.1f}]  "
                f"(p5={ecc_p5:.1f}  p95={ecc_p95:.1f})"
            )

    print(f"Saved: {out_path}")


def print_summary_table(res: dict) -> None:
    """Print side-by-side EWT vs Ellipsoidal results table."""
    snr_in = res["snr_in"]

    header = (
        f"{'SNR':>4} | "
        f"{'EWT_X':>7} {'dX':>5} | {'EWT_Y':>7} {'dY':>5} | "
        f"{'ELL_X':>7} {'dX':>5} | {'ELL_Y':>7} {'dY':>5} | "
        f"{'RMSE_n':>8} | {'RMSE_ewt':>9} | {'RMSE_ell':>9} | "
        f"{'EWT win':>8}"
    )
    sep = "─" * len(header)
    print("\n" + "═" * len(header))
    print(header)
    print(sep)
    for i, snr in enumerate(snr_in):
        ewt_better = res["ell_rmse"][i] - res["ewt_rmse"][i]
        winner = f"EWT +{ewt_better:.4f}" if ewt_better > 0 else f"ELL +{-ewt_better:.4f}"
        print(
            f"{snr:>4} | "
            f"{res['ewt_snr_out_x'][i]:>7.2f} {res['ewt_snr_out_x'][i]-snr:>+5.2f} | "
            f"{res['ewt_snr_out_y'][i]:>7.2f} {res['ewt_snr_out_y'][i]-snr:>+5.2f} | "
            f"{res['ell_snr_out_x'][i]:>7.2f} {res['ell_snr_out_x'][i]-snr:>+5.2f} | "
            f"{res['ell_snr_out_y'][i]:>7.2f} {res['ell_snr_out_y'][i]-snr:>+5.2f} | "
            f"{res['rmse_noisy'][i]:>8.5f} | {res['ewt_rmse'][i]:>9.5f} | "
            f"{res['ell_rmse'][i]:>9.5f} | {winner:>12}"
        )
    print("═" * len(header))


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("EWT vs Ellipsoidal Topological Denoising — Chirp")
    print("=" * 70)
    print("EWT params        : pyewt, Meyer wavelets, N=8 modes, localmaxmin, soft VisuShrink")
    print("Ellipsoidal params: ell_max_scale=2.5, resolution=20, pca_n=3, K=None, adaptive")
    print()

    SNR_RANGE  = np.arange(0, 11)      # 0, 1, 2, …, 10 dB
    N_REAL     = 10
    BASE_SEED  = 2025
    SEEDS      = [BASE_SEED + i for i in range(N_REAL)]

    COMMON_KW = dict(
        snr_range      = SNR_RANGE,
        n_modes        = 8,
        threshold_rule = "soft",
        ell_max_scale  = 2.5,
        ell_resolution = 20,
        pca_n          = 3,
        pca_k          = None,
        shrinkage      = False,
    )

    # ── Single reference realisation (for filtered-signal figures) ────────────
    print(f"Running reference realisation (seed={BASE_SEED}) ...")
    results_ref = run_experiment(**COMMON_KW, seed=BASE_SEED)

    # ── Monte Carlo: average RMSE over N_REAL realisations ───────────────────
    rmse_keys = [
        "ewt_rmse", "ewt_rmse_x", "ewt_rmse_y",
        "ell_rmse", "ell_rmse_x", "ell_rmse_y",
        "rmse_noisy", "rmse_noisy_x", "rmse_noisy_y",
    ]
    accum = {k: np.zeros(len(SNR_RANGE)) for k in rmse_keys}

    for i, seed in enumerate(SEEDS):
        print(f"Realisation {i+1}/{N_REAL} (seed={seed}) ...")
        r = run_experiment(**COMMON_KW, seed=seed)
        for k in rmse_keys:
            accum[k] += np.array(r[k])

    # Build averaged results dict (keep signals from reference realisation)
    results_avg = dict(results_ref)          # shallow copy
    for k in rmse_keys:
        results_avg[k] = (accum[k] / N_REAL).tolist()

    print_summary_table(results_avg)

    # ── Thesis figures ────────────────────────────────────────────────────────
    APPENDIX_IMG_DIR = (
        "/Users/omereryilmaz/Desktop/Gozum gormesin/"
        "PhD THESIS FIGURES/UoB_Thesis_LaTeX_Template__3_/appendix/images"
    )

    print("\nSaving RMSE vs SNR PDFs (averaged over 10 realisations) ...")
    plot_rmse_vs_snr_thesis(results_avg, out_dir=APPENDIX_IMG_DIR)

    print("\nSaving thesis-format filtered signal PDFs (reference realisation) ...")
    plot_filtered_signals_thesis(results_ref, snr_showcase=[0, 5, 10],
                                 out_dir=APPENDIX_IMG_DIR)

    print("\nDone. All figures saved to:", APPENDIX_IMG_DIR)
