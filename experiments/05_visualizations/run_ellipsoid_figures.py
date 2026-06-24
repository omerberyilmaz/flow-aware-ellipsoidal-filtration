"""
run_ellipsoid_figures.py

Methodology figures for the ellipsoidal filtration:

  (1) Comparison figure: Gaussian-weighted vs uniform-weighted local PCA.
      Ellipsoids at a fixed H1 death scale along the full trajectory.
      → figures/ellipsoids_demo/ellipsoids_comparison.pdf

  (2) Local neighbourhood figure: temporal-only, spatial-only,
      and spatio–temporal neighbours plus the ellipsoid at index i0.
      → figures/ellipsoids_demo/local_neighbourhood_i<i0>.pdf

Run from the repo root:
  source tda-env/bin/activate
  python experiments/05_visualizations/run_ellipsoid_figures.py
"""

import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from sklearn.neighbors import NearestNeighbors

from shared.utils.data_generator import generate_hamiltonian_point_cloud
from shared.utils.data_processing import load_and_process_data
from shared.filtrations.ellipsoidal import ellipsoid_filtration
from shared.filtrations.persistence import extract_h1_paper_scales
from shared.utils.figstyle import OKABE_ITO, fig_size_mm, MM
from shared.utils.intersection import check_intersection

OUT_DIR = Path(__file__).parent / "figures" / "ellipsoids_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ────────────────────────────────────────────────────────────────
T         = 27.22   # same as original method_figuru.py
H_STEP    = 0.08
EPSILON   = 0.39
OMEGA     = 3
R_EXP     = 5
NOISE_STD = 0.05
SEED      = 0

N          = 3      # temporal half-window for local PCA
K_SPATIAL  = 3 * N  # KNN neighbours for local neighbourhood illustration
I0         = 50     # index to highlight in local neighbourhood figure

MAX_EDGE   = 2.0    # same as Experiment 01 ellipsoid filtration
RESOLUTION = 15


# ── Helper: draw an ellipse from an inverse-covariance matrix ─────────────────
def _draw_ellipse(ax, centre, sigma_inv, **kw):
    """Add a Matplotlib Ellipse patch from a 2×2 inverse-covariance matrix."""
    w, V = np.linalg.eigh(sigma_inv)          # eigenvalues of Σ⁻¹ = 1/σᵢ²
    semi_axes = 1.0 / np.sqrt(np.maximum(w, 1e-12))  # σᵢ
    angle = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
    patch = Ellipse(centre, 2 * semi_axes[0], 2 * semi_axes[1],
                    angle=angle, **kw)
    ax.add_patch(patch)


# ── Helper: select scale from longest H1 bar ─────────────────────────────────
def _h1_death_scale(persistence):
    H1 = [(b, d) for dim, (b, d) in persistence if dim == 1 and np.isfinite(d)]
    if not H1:
        return 1.0
    b, d = max(H1, key=lambda bd: bd[1] - bd[0])
    return d


# ── Figure 1: Gaussian vs uniform ellipsoids (side-by-side) ──────────────────
def _make_sigmas(ev, evc, scale):
    """Return (sigma_inv_list, sigma_list) for check_intersection and drawing.
    sigma_inv[i] = V diag(1/r²) Vᵀ  — used for drawing (eigenvalues give semi-axes)
    sigma[i]     = V diag(r²)  Vᵀ   — used for check_intersection (covariance)
    """
    r_all = scale * np.sqrt(np.maximum(ev, 1e-12))   # (n, d)
    # covariance:     V diag(r²) Vᵀ  via einsum, same as ellipsoidal.py
    sigmas     = np.einsum('ndi,ni,nei->nde', evc, r_all**2,       evc)
    sigmas_inv = np.einsum('ndi,ni,nei->nde', evc, 1.0 / r_all**2, evc)
    return sigmas_inv, sigmas


def fig_comparison(pts, ev_gauss, evc_gauss, ev_nk, evc_nk, scale, i0):
    """
    Two-panel figure: left = Gaussian-weighted local PCA ellipsoids,
    right = uniform (no-kernel) local PCA ellipsoids.
    """
    sinv_g, sig_g = _make_sigmas(ev_gauss, evc_gauss, scale)
    sinv_nk, sig_nk = _make_sigmas(ev_nk,   evc_nk,   scale)

    n = len(pts)

    with mpl.rc_context({"text.usetex": False}):
        fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 80 * MM))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.12, wspace=0.10)

        titles     = ["Gaussian-weighted PCA", "Uniform (no kernel) PCA"]
        sinv_list  = [sinv_g,  sinv_nk]   # Σ⁻¹ — for drawing
        sig_list   = [sig_g,   sig_nk]    # Σ   — for check_intersection
        col_ell = OKABE_ITO["green"]
        col_pt  = OKABE_ITO["black"]

        for ax, title, sinv, sig in zip(axes, titles, sinv_list, sig_list):
            # Intersection edges — pass covariance Σ, matching ellipsoidal.py
            for i in range(n):
                for j in range(i + 1, n):
                    disp = pts[j] - pts[i]
                    if check_intersection(sig[i], sig[j], disp):
                        ax.plot([pts[i, 0], pts[j, 0]],
                                [pts[i, 1], pts[j, 1]],
                                color=OKABE_ITO["blue"], lw=0.5, alpha=0.4, zorder=1)

            # Background points
            ax.scatter(pts[:, 0], pts[:, 1], s=8, color=col_pt,
                       alpha=0.25, linewidths=0, zorder=2)

            # Ellipsoids — draw from Σ⁻¹
            for (cx, cy), sigma_inv in zip(pts, sinv):
                _draw_ellipse(ax, (cx, cy), sigma_inv,
                              facecolor=col_ell, alpha=0.12,
                              edgecolor="none", zorder=3)

            # Highlight i0
            ax.scatter(*pts[i0], s=60, color=col_ell, edgecolors="black",
                       linewidths=1.2, zorder=6, label=f"i₀ = {i0}")

            ax.set_aspect("equal")
            ax.set_title(title, fontsize=9, pad=4)
            ax.set_xlabel("p", fontsize=8)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
            ax.tick_params(labelsize=7)

        axes[0].set_ylabel("q", fontsize=8)
        axes[0].legend(fontsize=7, frameon=False, loc="upper right")

        out = OUT_DIR / "ellipsoids_comparison.pdf"
        fig.savefig(out, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"Saved → {out}")


# ── Figure 2: local neighbourhood at i0 ──────────────────────────────────────
def fig_local_neighbourhood(pts, ev_gauss, evc_gauss, scale, i0,
                            xlim, ylim, K_spatial):
    """
    Single-panel figure showing temporal, spatial, and spatio-temporal
    neighbours plus the Gaussian ellipsoid at i0.
    """
    n = len(pts)
    params, _ = _make_sigmas(ev_gauss, evc_gauss, scale)  # Σ⁻¹ for drawing

    # Temporal indices (cyclic)
    t_idx = np.arange(i0 - N, i0 + N + 1) % n
    t_idx = t_idx[t_idx != i0]

    # Spatial indices (KNN)
    knn = NearestNeighbors(n_neighbors=K_spatial + 1, metric="euclidean").fit(pts)
    _, idxs = knn.kneighbors(pts[i0:i0 + 1])
    s_idx = idxs[0, 1:]
    s_idx = s_idx[s_idx != i0]

    st_idx = np.intersect1d(t_idx, s_idx)
    t_only = np.setdiff1d(t_idx, st_idx)
    s_only = np.setdiff1d(s_idx, st_idx)

    with mpl.rc_context({"text.usetex": False}):
        fig, ax = plt.subplots(figsize=(88 * MM, 80 * MM))
        fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.12)

        # Trajectory direction arrows: draw for a range wider than temporal window
        # so the flow is always visible; axis limits clip the rest.
        arrow_range = range(max(0, i0 - N - 4), min(n - 1, i0 + N + 4))
        for k in arrow_range:
            pi, pj = pts[k], pts[k + 1]
            ax.annotate("", xy=pj, xytext=pi,
                        arrowprops=dict(arrowstyle="-|>",
                                        mutation_scale=10,
                                        lw=1.1,
                                        color=OKABE_ITO["purple"],
                                        linestyle="dashed",
                                        alpha=0.7),
                        zorder=0)

        # Background points
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=OKABE_ITO["black"],
                   alpha=0.15, linewidths=0, zorder=1)

        # Spatio-temporal neighbours (orange + blue border)
        if len(st_idx):
            ax.scatter(pts[st_idx, 0], pts[st_idx, 1], s=45,
                       facecolor=OKABE_ITO["orange"], edgecolors=OKABE_ITO["blue"],
                       linewidths=1.0, alpha=1.0, label="Spatio-temporal", zorder=4)

        # Temporal-only (orange, no border)
        if len(t_only):
            ax.scatter(pts[t_only, 0], pts[t_only, 1], s=45,
                       facecolor=OKABE_ITO["orange"], edgecolors="none",
                       alpha=0.85, label="Temporal", zorder=3)

        # Spatial-only (blue, no border)
        if len(s_only):
            ax.scatter(pts[s_only, 0], pts[s_only, 1], s=45,
                       facecolor=OKABE_ITO["blue"], edgecolors="none",
                       alpha=0.85, label="Spatial", zorder=3)

        # Ellipsoid at i0 (Gaussian)
        _draw_ellipse(ax, tuple(pts[i0]), params[i0],
                      facecolor=OKABE_ITO["green"], edgecolor=OKABE_ITO["green"],
                      alpha=0.25, linewidth=0, zorder=2)

        # Centre point
        ax.scatter(*pts[i0], s=55, facecolor=OKABE_ITO["green"],
                   edgecolors="black", linewidths=1.2, alpha=1.0,
                   label=f"Centre (i₀={i0})", zorder=5)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("p", fontsize=8)
        ax.set_ylabel("q", fontsize=8)
        ax.legend(fontsize=7, frameon=True, framealpha=0.85, edgecolor="0.6",
                  loc="best")
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        ax.tick_params(labelsize=7)

        out = OUT_DIR / f"local_neighbourhood_i{i0}.pdf"
        fig.savefig(out, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"Saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # 1. Generate Hamiltonian trajectory
    print("Generating trajectory …")
    pts = generate_hamiltonian_point_cloud(
        T=T, h=H_STEP, epsilon=EPSILON, omega=OMEGA, r=R_EXP,
        noise_std=NOISE_STD, seed=SEED,
    )
    print(f"  Points: {pts.shape}")

    # 2. Run ellipsoid filtration (uses Gaussian by default) to get H1 scale
    print("Ellipsoid filtration …")
    st, persistence, pts_proc, _, _ = ellipsoid_filtration(
        pts, resolution=RESOLUTION, max_edge_length=MAX_EDGE,
        adaptive=True, N=N,
    )
    scales = extract_h1_paper_scales(st)
    scale  = scales["birth"]          # low scale → individual ellipsoids visible
    print(f"  H1 birth scale: {scale:.4f}  (death: {scales['death']:.4f})")

    # 3. Local PCA — Gaussian kernel
    print("Local PCA (Gaussian) …")
    pts_g, _, ev_g, evc_g = load_and_process_data(
        pts_proc, N=N, K=None, cyclic=True, kernel="gaussian",
    )

    # 4. Local PCA — uniform (no kernel)
    print("Local PCA (uniform) …")
    pts_nk, _, ev_nk, evc_nk = load_and_process_data(
        pts_proc, N=N, K=None, cyclic=True, kernel="none",
    )

    # 5. Zoom window for local figure (union of temporal + spatial neighbours at i0)
    n = len(pts_proc)
    t_idx_all = np.setdiff1d(np.arange(I0 - N, I0 + N + 1) % n, [I0])
    knn_tmp = NearestNeighbors(n_neighbors=K_SPATIAL + 1).fit(pts_proc)
    _, tmp_idx = knn_tmp.kneighbors(pts_proc[I0:I0 + 1])
    s_idx_all = tmp_idx[0, 1:]
    union_idx = np.union1d(t_idx_all, s_idx_all)
    x_min = pts_proc[union_idx, 0].min(); x_max = pts_proc[union_idx, 0].max()
    y_min = pts_proc[union_idx, 1].min(); y_max = pts_proc[union_idx, 1].max()
    pad   = 0.25 * max(x_max - x_min, y_max - y_min)
    xlim  = (x_min - pad, x_max + pad)
    ylim  = (y_min - pad, y_max + pad)

    # 6. Produce figures
    print("\nFigure 1 — comparison (Gaussian vs uniform) …")
    fig_comparison(pts_proc, ev_g, evc_g, ev_nk, evc_nk, scale, I0)

    print("Figure 2 — local neighbourhood …")
    fig_local_neighbourhood(pts_proc, ev_g, evc_g, scale, I0,
                            xlim, ylim, K_SPATIAL)

    print("\nDone.")
