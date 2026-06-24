#!/usr/bin/env python3
"""
directed_ellipsoid_explorer.py

Interactive directed ellipsoid intersection viewer.

Each ellipsoid has a direction arrow along its major axis.
The directed intersection test penalises directional mismatch:

    sim     = cos²(θ₁ − θ₂)  ∈ [0, 1]      direction similarity
    a_eff²  = a² · (1 − γ · (1 − sim))      effective major radius²

    γ = 0  →  purely spatial  (K_dir = K_standard, direction ignored)
    γ = 1  →  full penalty    (perpendicular directions → K_dir_min → 1,
                                no intersection regardless of overlap)

Left panel  : two directed ellipsoids (drag centres; arrows show direction).
Right panel : K_standard (dashed) and K_directed (solid); minima annotated.

'Save PDF' writes only the two panels (no sliders) to a numbered PDF.

Run:
  source tda-env/bin/activate
  python experiments/05_visualizations/directed_ellipsoid_explorer.py
"""

import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure
from matplotlib.widgets import Slider, Button
from scipy.linalg import eigh

from shared.utils.figstyle import OKABE_ITO

OUT_DIR = Path(__file__).parent / "figures" / "ellipsoids_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Maths ─────────────────────────────────────────────────────────────────────

def make_sigma(a: float, b: float, theta: float) -> np.ndarray:
    """Covariance Σ = V diag([a², b²]) Vᵀ."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([a**2, b**2]) @ R.T


def make_sigma_inv(a: float, b: float, theta: float) -> np.ndarray:
    """Inverse covariance Σ⁻¹ — eigenvalues give semi-axes for drawing."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([1.0 / a**2, 1.0 / b**2]) @ R.T


def K_curve(sA: np.ndarray, sB: np.ndarray, v: np.ndarray,
            n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """K(s) over s ∈ (0,1).  K_min < 0 ↔ disjoint."""
    try:
        mu, Phi = eigh(sA, b=sB)
    except Exception:
        lam = np.linspace(0.01, 0.99, n)
        return lam, np.ones(n)
    w2  = (Phi.T @ v) ** 2
    lam = np.linspace(0.01, 0.99, n)
    K   = 1.0 - (w2 * lam[:, None] * (1 - lam[:, None])
                 / (lam[:, None] + mu * (1 - lam[:, None]))).sum(axis=1)
    return lam, K


def direction_sim(t1: float, t2: float) -> float:
    """cos²(θ₁ − θ₂) — 1 when parallel, 0 when perpendicular."""
    return np.cos(t1 - t2) ** 2


def make_sigma_directed(a: float, b: float, theta: float,
                        sim: float, gamma: float) -> np.ndarray:
    """Covariance with direction-penalised major axis for K_directed."""
    EPS = 1e-6
    a_eff2 = max(a**2 * (1.0 - gamma * (1.0 - sim)), EPS)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([a_eff2, b**2]) @ R.T


# ── State ─────────────────────────────────────────────────────────────────────

state = {
    "c1": np.array([-0.9,  0.0]),
    "c2": np.array([ 0.9,  0.0]),
    "a1": 0.70, "b1": 0.30, "t1":  0.0,
    "a2": 0.60, "b2": 0.30, "t2":  np.pi / 2,
    "gamma": 0.8,
}
drag    = {"who": None, "offset": np.zeros(2)}
_save_n = [0]

COL1 = OKABE_ITO["blue"]
COL2 = OKABE_ITO["orange"]

# ── Layout ────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(12, 7))
fig.patch.set_facecolor("white")

gs_top = fig.add_gridspec(1, 2, left=0.06, right=0.97,
                           top=0.95, bottom=0.40, wspace=0.28)
ax_ell = fig.add_subplot(gs_top[0])
ax_K   = fig.add_subplot(gs_top[1])

gs_sl = fig.add_gridspec(3, 8, left=0.08, right=0.97,
                          top=0.33, bottom=0.04, hspace=0.70, wspace=0.55)

def _sl(row, col, label, lo, hi, init):
    ax = fig.add_subplot(gs_sl[row, col])
    return Slider(ax, label, lo, hi, valinit=init, color="0.75", track_color="0.90")

sl = {
    "a1":    _sl(0, 0, "a₁",        0.10, 2.5, state["a1"]),
    "b1":    _sl(1, 0, "b₁",        0.10, 2.5, state["b1"]),
    "t1":    _sl(2, 0, "θ₁",  -np.pi, np.pi, state["t1"]),
    "a2":    _sl(0, 4, "a₂",        0.10, 2.5, state["a2"]),
    "b2":    _sl(1, 4, "b₂",        0.10, 2.5, state["b2"]),
    "t2":    _sl(2, 4, "θ₂",  -np.pi, np.pi, state["t2"]),
    "gamma": _sl(1, 2, "γ (dir. weight)", 0.0, 1.0, state["gamma"]),
}

fig.text(0.12, 0.345, "E₁  (blue)",   fontsize=8, fontweight="bold", color=COL1)
fig.text(0.60, 0.345, "E₂  (orange)", fontsize=8, fontweight="bold", color=COL2)
fig.text(0.34, 0.345, "Direction",    fontsize=8, fontweight="bold", color="0.4")

btn_ax   = fig.add_subplot(gs_sl[1, 7])
save_btn = Button(btn_ax, "Save\nPDF", color="0.88", hovercolor="0.76")


# ── Drawing logic ─────────────────────────────────────────────────────────────

def _fill_axes(ax_e, ax_k):
    """Draw current state into ax_e (ellipsoids) and ax_k (K(s))."""
    c1 = state["c1"];  c2 = state["c2"]
    a1, b1, t1 = state["a1"], state["b1"], state["t1"]
    a2, b2, t2 = state["a2"], state["b2"], state["t2"]
    gamma = state["gamma"]

    v   = c2 - c1
    sim = direction_sim(t1, t2)

    sA_std = make_sigma(a1, b1, t1)
    sB_std = make_sigma(a2, b2, t2)
    sA_dir = make_sigma_directed(a1, b1, t1, sim, gamma)
    sB_dir = make_sigma_directed(a2, b2, t2, sim, gamma)

    lam, K_std = K_curve(sA_std, sB_std, v)
    _,   K_dir = K_curve(sA_dir, sB_dir, v)

    K_std_min = float(K_std.min())
    K_dir_min = float(K_dir.min())

    std_intersects = K_std_min >= 0
    dir_intersects = K_dir_min >= 0

    # ── Ellipsoid panel ───────────────────────────────────────────────────
    ax_e.cla()

    for cx, cy, a, b, t, col in [
        (*c1, a1, b1, t1, COL1),
        (*c2, a2, b2, t2, COL2),
    ]:
        sinv = make_sigma_inv(a, b, t)
        w_e, V_e = np.linalg.eigh(sinv)
        sa = 1.0 / np.sqrt(np.maximum(w_e, 1e-12))
        angle = np.degrees(np.arctan2(V_e[1, 0], V_e[0, 0]))
        ax_e.add_patch(mpatches.Ellipse(
            (cx, cy), 2*sa[0], 2*sa[1], angle=angle,
            facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.8, zorder=2))

        dx, dy = a * np.cos(t), a * np.sin(t)
        ax_e.annotate("",
            xy=(cx + dx, cy + dy), xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color=col,
                            lw=2.0, mutation_scale=14),
            zorder=5)
        ax_e.plot(cx, cy, "o", color=col, ms=6, zorder=6)

    std_col = OKABE_ITO["green"] if std_intersects else OKABE_ITO["red"]
    dir_col = OKABE_ITO["green"] if dir_intersects else OKABE_ITO["red"]
    sim_pct = sim * 100

    info = (f"sim={sim_pct:.0f}%   "
            f"spatial: {'✓' if std_intersects else '✗'}  "
            f"directed (γ={gamma:.1f}): {'✓' if dir_intersects else '✗'}")
    ax_e.text(0.50, 0.02, info,
              transform=ax_e.transAxes, fontsize=8, color="0.3",
              ha="center", va="bottom")

    ax_e.set_xlim(-3.2, 3.2);  ax_e.set_ylim(-3.2, 3.2)
    ax_e.set_aspect("equal")
    ax_e.axhline(0, color="0.88", lw=0.5);  ax_e.axvline(0, color="0.88", lw=0.5)
    ax_e.set_xlabel("x", fontsize=9);  ax_e.set_ylabel("y", fontsize=9)
    ax_e.tick_params(labelsize=8)
    for sp in ax_e.spines.values():
        sp.set_linewidth(0.7)

    # ── K(s) panel ────────────────────────────────────────────────────────
    ax_k.cla()

    ax_k.plot(lam, K_std, color="0.60", lw=1.5, ls="--",
              label=f"K_standard  (min={K_std_min:+.3f})", zorder=2)
    ax_k.plot(lam, K_dir, color=OKABE_ITO["purple"], lw=2.0,
              label=f"K_directed  (min={K_dir_min:+.3f})", zorder=3)
    ax_k.axhline(0, color="0.3", lw=0.9, ls="--", zorder=2)

    ax_k.fill_between(lam, K_dir, 0, where=(K_dir < 0),
                       color=OKABE_ITO["red"],   alpha=0.20)
    ax_k.fill_between(lam, K_dir, 0, where=(K_dir >= 0),
                       color=OKABE_ITO["green"], alpha=0.08)

    i_std = int(np.argmin(K_std))
    i_dir = int(np.argmin(K_dir))
    ax_k.plot(lam[i_std], K_std_min, "o", color="0.50", ms=6, zorder=4)
    ax_k.plot(lam[i_dir], K_dir_min, "o", color=OKABE_ITO["purple"], ms=6, zorder=5)

    penalty = K_dir_min - K_std_min
    ax_k.annotate(f"penalty = {penalty:+.3f}",
                  xy=(lam[i_dir], (K_std_min + K_dir_min) / 2),
                  xytext=(0.55, 0.45), textcoords="axes fraction",
                  fontsize=8, color=OKABE_ITO["purple"],
                  arrowprops=dict(arrowstyle="->", lw=0.8,
                                  color=OKABE_ITO["purple"], alpha=0.6))

    ax_k.set_xlim(0, 1)
    ax_k.set_xlabel("s", fontsize=9)
    ax_k.set_ylabel("K(s)", fontsize=9)
    ax_k.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax_k.grid(True, lw=0.35, alpha=0.40)
    ax_k.tick_params(labelsize=8)
    for sp in ax_k.spines.values():
        sp.set_linewidth(0.7)


def redraw():
    _fill_axes(ax_ell, ax_K)
    fig.canvas.draw_idle()


# ── Callbacks ─────────────────────────────────────────────────────────────────

def _on_slider(_val):
    for k in ("a1", "b1", "t1", "a2", "b2", "t2", "gamma"):
        state[k] = sl[k].val
    redraw()

for s in sl.values():
    s.on_changed(_on_slider)

DRAG_RADIUS = 0.40

def _on_press(event):
    if event.inaxes is not ax_ell or event.xdata is None:
        return
    pt = np.array([event.xdata, event.ydata])
    for key in ("c1", "c2"):
        if np.linalg.norm(pt - state[key]) < DRAG_RADIUS:
            drag["who"]    = key
            drag["offset"] = state[key] - pt
            return

def _on_motion(event):
    if drag["who"] is None or event.inaxes is not ax_ell or event.xdata is None:
        return
    state[drag["who"]] = np.array([event.xdata, event.ydata]) + drag["offset"]
    redraw()

def _on_release(_event):
    drag["who"] = None

fig.canvas.mpl_connect("button_press_event",   _on_press)
fig.canvas.mpl_connect("motion_notify_event",  _on_motion)
fig.canvas.mpl_connect("button_release_event", _on_release)


# ── Save PDF (clean: panels only, no sliders) ─────────────────────────────────

def _on_save(_event):
    _save_n[0] += 1
    path = OUT_DIR / f"directed_intersection_{_save_n[0]:02d}.pdf"

    fig_c = Figure(figsize=(10, 4.5), facecolor="white")
    ax_e = fig_c.add_subplot(1, 2, 1)
    ax_k = fig_c.add_subplot(1, 2, 2)
    fig_c.subplots_adjust(left=0.08, right=0.97, top=0.97, bottom=0.12, wspace=0.30)
    _fill_axes(ax_e, ax_k)
    fig_c.savefig(path, bbox_inches="tight", dpi=300)
    print(f"Saved → {path}")

save_btn.on_clicked(_on_save)

# ── Launch ────────────────────────────────────────────────────────────────────
redraw()
plt.show()
