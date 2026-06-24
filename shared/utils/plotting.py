"""
Shared plotting utilities for TDA experiments.

Provides panel-level drawing functions and 1×4 grid figures for:
  - Vietoris–Rips filtration
  - Ellipsoidal filtration
  - Fermat distance filtration
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from pathlib import Path

from shared.utils.intersection import check_intersection

# ── Colour palette (Okabe–Ito, colour-blind safe) ──────────────────────────
OKABE_ITO = {
    "black":  "#000000",
    "green":  "#009E73",
    "purple": "#CC79A7",
}

EDGE_COL  = OKABE_ITO["purple"]
SHAPE_COL = OKABE_ITO["green"]
PT_COL    = OKABE_ITO["black"]


# ── Helpers ─────────────────────────────────────────────────────────────────

def get_shared_xy_limits(points: np.ndarray, pad: float = 0.06):
    """Return (xlim, ylim) with a small padding around the point cloud."""
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    dx, dy = xmax - xmin, ymax - ymin
    return (
        (xmin - pad * dx, xmax + pad * dx),
        (ymin - pad * dy, ymax + pad * dy),
    )


def _clean_panel(ax):
    """Remove ticks, spines; set equal aspect ratio."""
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_aspect("equal")


def _scale_label(ax, text: str):
    """Add a scale annotation in the bottom-right corner."""
    ax.text(
        0.98, 0.02, text,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=14, color="black",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="none", alpha=0.75),
    )


def _save(fig, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {filename}")


# ── Vietoris–Rips panel ─────────────────────────────────────────────────────

def draw_vr_panel(ax, points: np.ndarray, eps: float,
                  xlim=None, ylim=None):
    """Draw one Vietoris–Rips panel at scale ε."""
    if xlim is not None: ax.set_xlim(*xlim)
    if ylim is not None: ax.set_ylim(*ylim)

    r = 0.5 * eps
    for c in points:
        ax.add_patch(Circle(c, radius=r,
                            edgecolor=SHAPE_COL, facecolor=SHAPE_COL,
                            lw=0.6, alpha=0.3, zorder=1))

    if len(points) > 1:
        I, J = np.triu_indices(len(points), k=1)
        dists = np.linalg.norm(points[I] - points[J], axis=1)
        for i, j in zip(I[dists <= eps], J[dists <= eps]):
            ax.plot([points[i, 0], points[j, 0]],
                    [points[i, 1], points[j, 1]],
                    color=EDGE_COL, lw=0.6, alpha=0.6, zorder=2)

    ax.scatter(points[:, 0], points[:, 1],
               s=10, color=PT_COL, zorder=3)
    _clean_panel(ax)
    _scale_label(ax, rf"$\varepsilon = {eps:.3f}$")


# ── Ellipsoidal panel ────────────────────────────────────────────────────────

def draw_ellipsoid_panel(ax, points: np.ndarray,
                         eigenvalues: np.ndarray,
                         eigenvectors: np.ndarray,
                         scale: float,
                         xlim=None, ylim=None):
    """Draw one Ellipsoidal filtration panel at the given scale."""
    if xlim is not None: ax.set_xlim(*xlim)
    if ylim is not None: ax.set_ylim(*ylim)

    n = len(points)
    for i in range(n):
        r = scale * np.sqrt(eigenvalues[i])
        V = eigenvectors[i]
        theta = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
        ax.add_patch(Ellipse(
            xy=points[i], width=2 * r[0], height=2 * r[1], angle=theta,
            edgecolor=SHAPE_COL, facecolor=SHAPE_COL,
            lw=0.6, alpha=0.3, zorder=1,
        ))

    for i in range(n - 1):
        r_i = scale * np.sqrt(eigenvalues[i])
        V_i = eigenvectors[i]
        A_inv_i = np.linalg.inv(V_i @ np.diag(1 / r_i**2) @ V_i.T)
        for j in range(i + 1, n):
            r_j = scale * np.sqrt(eigenvalues[j])
            V_j = eigenvectors[j]
            B_inv_j = np.linalg.inv(V_j @ np.diag(1 / r_j**2) @ V_j.T)
            if check_intersection(A_inv_i, B_inv_j, points[j] - points[i]):
                ax.plot([points[i, 0], points[j, 0]],
                        [points[i, 1], points[j, 1]],
                        color=EDGE_COL, lw=0.6, alpha=0.6, zorder=2)

    ax.scatter(points[:, 0], points[:, 1],
               s=10, color=PT_COL, zorder=3)
    _clean_panel(ax)
    _scale_label(ax, rf"$s = {scale:.3f}$")


# ── Fermat panel ─────────────────────────────────────────────────────────────

def draw_fermat_panel(ax, cloud: np.ndarray, D_F: np.ndarray, eps: float):
    """Draw one Fermat filtration panel at threshold ε."""
    n = cloud.shape[0]
    I, J = np.triu_indices(n, k=1)
    keep = D_F[I, J] <= float(eps)

    for i, j in zip(I[keep], J[keep]):
        ax.plot([cloud[i, 0], cloud[j, 0]],
                [cloud[i, 1], cloud[j, 1]],
                lw=0.6, alpha=0.9, color=EDGE_COL, zorder=2)

    ax.scatter(cloud[:, 0], cloud[:, 1],
               s=10, color=PT_COL, zorder=3)
    _clean_panel(ax)
    _scale_label(ax, rf"$s = {float(eps):.3f}$")


# ── 1×4 grid figures ─────────────────────────────────────────────────────────

def vr_grid(points: np.ndarray, scales, filename,
            *, xlim=None, ylim=None):
    """Save a 1×4 grid of Vietoris–Rips panels."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    for ax, eps in zip(axes, scales):
        draw_vr_panel(ax, points, eps, xlim=xlim, ylim=ylim)
    _save(fig, filename)


def ellipsoid_grid(points: np.ndarray, eigenvalues: np.ndarray,
                   eigenvectors: np.ndarray, scales, filename,
                   *, xlim=None, ylim=None):
    """Save a 1×4 grid of Ellipsoidal filtration panels."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    for ax, s in zip(axes, scales):
        draw_ellipsoid_panel(ax, points, eigenvalues, eigenvectors, s,
                             xlim=xlim, ylim=ylim)
    _save(fig, filename)


def fermat_grid(cloud: np.ndarray, D_F: np.ndarray, scales, filename):
    """Save a 1×4 grid of Fermat filtration panels."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    for ax, eps in zip(axes, scales):
        draw_fermat_panel(ax, cloud, D_F, eps)
    _save(fig, filename)
