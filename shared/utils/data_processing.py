"""
Local PCA feature extraction for 2D and 3D point clouds.

Used by the ellipsoidal filtration to compute per-point
neighbourhood orientation (eigenvectors) and scale (eigenvalues).
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors


# ── Geometric median (Weiszfeld) ────────────────────────────────────────────

def geometric_median(points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Compute the geometric median via Weiszfeld's algorithm."""
    y = np.mean(points, axis=0)
    while True:
        dists = np.linalg.norm(points - y, axis=1)
        weights = 1.0 / np.maximum(dists, 1e-12)
        y_new = np.sum(points * weights[:, None], axis=0) / np.sum(weights)
        if np.linalg.norm(y - y_new) < tol:
            return y_new
        y = y_new


# ── Local PCA ───────────────────────────────────────────────────────────────

def _gaussian_weights(neigh: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Normalised Gaussian weights centred at *anchor*.

    Bandwidth h is set to the median distance from anchor to its neighbours,
    making it fully data-adaptive (no manual parameter needed).
    """
    dists = np.linalg.norm(neigh - anchor, axis=1)
    h = np.median(dists) + 1e-12          # adaptive bandwidth
    w = np.exp(-0.5 * (dists / h) ** 2)
    s = w.sum()
    return w / s if s > 1e-12 else np.full(len(neigh), 1.0 / len(neigh))


def local_pca_features(
    data: np.ndarray,
    N: int = 3,
    K: int | None = None,
    metric: str = "euclidean",
    subset: np.ndarray | None = None,
    cyclic: bool = True,
    centre: str = "mean",
    shrinkage: bool = False,
    combine: str = "union",
    kernel: str = "gaussian",
):
    """
    Extract local PCA features for each point (or a subset of points).

    For each point x_i the neighbourhood is:
      - temporal neighbours: indices i-N … i+N (optionally cyclic)
      - spatial neighbours:  K nearest neighbours (only if K is not None)

    PCA is fitted on the neighbourhood to obtain local orientation
    (eigenvectors) and local scale (eigenvalues).

    Parameters
    ----------
    data      : (n, d) array — full dataset (d ∈ {2, 3}).
    N         : int          — temporal half-window.
    K         : int or None  — spatial KNN neighbours.
                               None = temporal neighbours only (no KNN).
    metric    : str          — distance metric for kNN (used only if K > 0).
    subset    : int array    — if given, compute PCA only at these indices.
    cyclic    : bool         — wrap temporal indices around the dataset.
    centre    : str          — neighbourhood centre: 'none' (default, anchors
                               ellipsoid at x_i) | 'mean' | 'median' |
                               'geometric_median'.
    shrinkage : bool         — if True, apply Ledoit-Wolf shrinkage to the
                               covariance matrix before eigendecomposition.
    combine   : str          — how to merge temporal and spatial neighbour
                               sets: 'union' (default) | 'intersection' |
                               'union_all'. 'union_all' takes the union of
                               kNN(x_j) for every j in the temporal window,
                               not just kNN(x_i). Intersection falls back to
                               temporal if fewer than d+1 points remain.
    kernel    : str          — neighbour weighting: 'gaussian' (default,
                               data-adaptive bandwidth = median distance) |
                               'none' (uniform weights, legacy behaviour).

    Returns
    -------
    centres      : (m, d)
    gradients    : (m, d)    — first eigenvector × sqrt(eigenvalue).
    eigenvalues  : (m, d)
    eigenvectors : (m, d, d) — columns are principal directions.
    """
    data = np.asarray(data, float)
    n, d = data.shape
    if d not in (2, 3):
        raise ValueError("Only 2D and 3D data are supported.")

    if subset is None:
        subset = np.arange(n)
    else:
        subset = np.asarray(subset, int)

    if kernel not in ("none", "gaussian"):
        raise ValueError(f"Unknown kernel: '{kernel}'. Use 'none' or 'gaussian'.")

    # Build spatial index only when K neighbours are requested
    if K is not None and K > 0:
        knn = NearestNeighbors(n_neighbors=K + 1, metric=metric).fit(data)
        spatial_idx = knn.kneighbors(return_distance=False)
    else:
        spatial_idx = None

    m = len(subset)
    centres      = np.empty((m, d))
    gradients    = np.empty((m, d))
    eigenvalues  = np.empty((m, d))
    eigenvectors = np.empty((m, d, d))

    lw = LedoitWolf() if shrinkage else None

    for j, i in enumerate(subset):
        # temporal neighbours
        if cyclic:
            t_idx = np.arange(i - N, i + N + 1) % n
        else:
            t_idx = np.arange(max(i - N, 0), min(i + N + 1, n))

        if spatial_idx is not None:
            if combine == "union":
                idx = np.union1d(t_idx, spatial_idx[i])
            elif combine == "union_all":
                idx = t_idx
                for j in t_idx:
                    idx = np.union1d(idx, spatial_idx[j])
            elif combine == "intersection":
                idx = np.intersect1d(t_idx, spatial_idx[i])
                if len(idx) < d + 1:
                    idx = t_idx
            else:
                raise ValueError(f"Unknown combine method: '{combine}'")
        else:
            idx = t_idx

        neigh = data[idx]

        # --- centre ---
        if centre == "none":
            c = data[i]
        elif centre == "mean":
            c = np.mean(neigh, axis=0)
        elif centre == "median":
            c = np.median(neigh, axis=0)
        elif centre == "geometric_median":
            c = geometric_median(neigh)
        else:
            raise ValueError(f"Unknown centre method: '{centre}'")

        neigh_c = neigh - c

        # --- covariance / eigendecomposition ---
        if kernel == "gaussian":
            # Weights always relative to x_i so the ellipsoid reflects local
            # geometry around the data point regardless of centre choice.
            w = _gaussian_weights(neigh, data[i])
            # Weighted data matrix: X_w s.t. X_w^T X_w = weighted covariance
            X_w = np.sqrt(w[:, None]) * neigh_c
            if shrinkage:
                # Fit Ledoit-Wolf on the sqrt-weight-scaled data
                lw.fit(X_w)
                cov = lw.covariance_
                lam, V = np.linalg.eigh(cov)
                lam, V = lam[::-1], V[:, ::-1]
            else:
                # SVD of X_w gives the weighted principal components
                _, S, Vt = np.linalg.svd(X_w, full_matrices=False)
                lam = S ** 2
                V   = Vt.T
                order = np.argsort(lam)[::-1]
                lam, V = lam[order], V[:, order]
        else:
            # kernel == "none": uniform weights (legacy behaviour)
            if shrinkage:
                lw.fit(neigh_c)
                cov = lw.covariance_
                lam, V = np.linalg.eigh(cov)
                lam, V = lam[::-1], V[:, ::-1]
            else:
                pca = PCA(n_components=d).fit(neigh_c)
                lam = pca.explained_variance_
                V   = pca.components_.T

        centres[j]      = c
        gradients[j]    = V[:, 0] * np.sqrt(lam[0])
        eigenvalues[j]  = lam
        eigenvectors[j] = V

    return centres, gradients, eigenvalues, eigenvectors


# ── Public API ──────────────────────────────────────────────────────────────

def load_and_process_data(
    input_data,
    N: int = 3,
    K: int | None = None,
    skiprows=None,
    delimiter: str = ",",
    segment=None,
    subset=None,
    cyclic: bool = True,
    centre: str = "mean",
    shrinkage: bool = False,
    combine: str = "union",
    kernel: str = "gaussian",
):
    """
    Load a point cloud (from file or array) and extract local PCA features.

    Parameters
    ----------
    input_data : str or np.ndarray
        File path (.csv) or a NumPy array of shape (n, 2) or (n, 3).
    N          : int        — temporal half-window for neighbourhood.
    K          : int|None   — spatial KNN neighbours. None = temporal only.
    skiprows   : int        — rows to skip when reading CSV.
    delimiter  : str        — CSV delimiter.
    segment    : slice|array — optional row selection after loading.
    subset     : int array  — compute PCA only at these indices.
    cyclic     : bool       — wrap temporal neighbours.
    centre     : str        — neighbourhood centre ('none' anchors at x_i).
    shrinkage  : bool       — Ledoit-Wolf shrinkage on covariance.
    kernel     : str        — 'gaussian' (adaptive weighted PCA) | 'none'.

    Returns
    -------
    centres, gradients, eigenvalues, eigenvectors
    """
    if isinstance(input_data, str):
        df = pd.read_csv(input_data, skiprows=skiprows, delimiter=delimiter)
        data = df.values
    elif isinstance(input_data, np.ndarray):
        data = input_data
    else:
        raise TypeError("input_data must be a file path or NumPy array.")

    if data.shape[1] not in (2, 3):
        raise ValueError("Data must have 2 or 3 columns.")

    if segment is not None:
        data = data[segment]

    return local_pca_features(
        data, N=N, K=K, subset=subset, cyclic=cyclic,
        centre=centre, shrinkage=shrinkage, combine=combine, kernel=kernel,
    )


def load_accelerometer_csv(path: str, skiprows: int = 18, sensor: int = 0) -> np.ndarray:
    """
    Load 3-axis accelerometer data from a Hasomed RehaGait CSV file.

    Parameters
    ----------
    path     : str — path to the CSV file.
    skiprows : int — header rows to skip (default 18).
    sensor   : int — 0 for first sensor, 1 for second sensor.

    Returns
    -------
    np.ndarray, shape (n, 3) — columns: [AccX, AccY, AccZ].
    """
    df = pd.read_csv(path, skiprows=skiprows, delimiter=";")
    cols = {0: ["AccX", "AccY", "AccZ"], 1: ["AccX.1", "AccY.1", "AccZ.1"]}
    if sensor not in cols:
        raise ValueError("sensor must be 0 or 1.")
    return df[cols[sensor]].values
