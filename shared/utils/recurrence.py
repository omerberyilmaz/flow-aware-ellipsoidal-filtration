"""
Recurrence time estimation utilities for periodic point clouds.
"""

import numpy as np


def recurrence_times_from_theta(theta: np.ndarray, min_lag: int = 1):
    """
    Ground-truth recurrence times from instantaneous phase.

    For each index i, find the first j > i+min_lag such that
    theta[j] - theta[i] >= 2π.

    Parameters
    ----------
    theta   : (n,) instantaneous phase in radians (monotone increasing).
    min_lag : minimum index separation before searching.

    Returns
    -------
    rec_times : (m,) int
    indices   : (m,) int — indices where a recurrence was found
    """
    n = len(theta)
    rec_times, indices = [], []
    for i in range(n):
        target = theta[i] + 2 * np.pi
        for j in range(i + min_lag, n):
            if theta[j] >= target:
                rec_times.append(j - i)
                indices.append(i)
                break
    return np.array(rec_times, dtype=int), np.array(indices, dtype=int)


def create_ellipsoid_params(eigenvalues: np.ndarray,
                             eigenvectors: np.ndarray,
                             scale: float) -> np.ndarray:
    """
    Build per-point inverse covariance matrices for the containment test.

    Point x_j is inside the ellipsoid centred at x_i iff
    (x_j - x_i)^T @ inv_sigma_i @ (x_j - x_i) <= 1,
    where semi-axes are r_k = scale * sqrt(lambda_k).

    Parameters
    ----------
    eigenvalues  : (n, d)
    eigenvectors : (n, d, d) — columns are principal directions
    scale        : float

    Returns
    -------
    inv_sigmas : (n, d, d)
    """
    r = scale * np.sqrt(eigenvalues)          # (n, d)
    return np.einsum('ndi,ni,nei->nde', eigenvectors, 1.0 / r**2, eigenvectors)


def create_ellipsoid_params_shape_only(eigenvalues: np.ndarray,
                                        eigenvectors: np.ndarray,
                                        scale: float) -> np.ndarray:
    """
    Build per-point inverse covariance matrices with uniform major-axis size.

    Unlike create_ellipsoid_params, the ellipsoid size does not depend on the
    local PCA eigenvalue magnitude (which tracks trajectory speed).  Only the
    shape (aspect ratio λ₂/λ₁) is taken from PCA, so scale has a consistent
    interpretation across all points: distance along the tangent direction that
    counts as a recurrence.

        r_k = scale * sqrt(λ_k / λ₁)   →   r₁ = scale,  r₂ = scale·√(λ₂/λ₁)

    Parameters
    ----------
    eigenvalues  : (n, d)
    eigenvectors : (n, d, d) — columns are principal directions
    scale        : float — semi-axis length along the principal direction

    Returns
    -------
    inv_sigmas : (n, d, d)
    """
    normalized = eigenvalues / eigenvalues[:, 0:1]   # → [1, λ₂/λ₁, ...]
    r = scale * np.sqrt(normalized)
    return np.einsum('ndi,ni,nei->nde', eigenvectors, 1.0 / r**2, eigenvectors)


def detect_recurrence_periods(
    points: np.ndarray,
    ellipsoid_params: np.ndarray | None = None,
    radii: float | None = None,
    use_ellipsoids: bool = True,
    min_lag: int = 1,
    max_search: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each point i, find the first return time into its neighbourhood.

    The trajectory must exit the neighbourhood before re-entry is counted.

    Parameters
    ----------
    points           : (n, d)
    ellipsoid_params : (n, d, d) inverse covariance matrices (use_ellipsoids=True)
    radii            : float ball radius (use_ellipsoids=False)
    use_ellipsoids   : bool
    min_lag          : int — minimum index gap before search begins
    max_search       : int or None — search window length (None = full signal)

    Returns
    -------
    rec_times : (m,) int
    indices   : (m,) int
    """
    n = len(points)
    if max_search is None:
        max_search = n

    rec_times, indices = [], []
    for i in range(n):
        center = points[i]
        exited = False
        for j in range(i + min_lag, min(i + max_search, n)):
            if use_ellipsoids:
                d = points[j] - center
                inside = float(d @ ellipsoid_params[i] @ d) <= 1.0
            else:
                inside = np.linalg.norm(points[j] - center) <= radii

            if not exited:
                if not inside:
                    exited = True
            else:
                if inside:
                    rec_times.append(j - i)
                    indices.append(i)
                    break

    return np.array(rec_times, dtype=int), np.array(indices, dtype=int)


def select_scales_from_H1(persistence, n_scales: int = 4) -> list[float]:
    """
    Return n_scales values within the lifetime of the most persistent H1 feature.

    Scales are evenly spaced in [birth, death] — the topologically justified
    range where the loop is visible.  The midpoint (birth+death)/2 is the
    canonical single-scale choice (most stable point in the lifetime).

    Parameters
    ----------
    persistence : gudhi persistence list — (dim, (birth, death)) pairs
    n_scales    : number of scale values (n_scales=1 returns the midpoint)

    Returns
    -------
    list of floats — linspace(birth, death, n_scales)
    """
    H1 = [(b, d) for dim, (b, d) in persistence
          if dim == 1 and np.isfinite(d)]
    if not H1:
        return [1.0] * n_scales
    b, d = max(H1, key=lambda bd: bd[1] - bd[0])
    return list(np.linspace(b, d, n_scales))
