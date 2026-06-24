# KNN, spherical, and ellipsoidal neighbourhood filters for point cloud denoising.

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Graph constructors
# ---------------------------------------------------------------------------

def construct_graph_knn(points: np.ndarray, k: int) -> dict[int, np.ndarray]:
    """Build a k-nearest-neighbour graph."""
    k = int(k)
    distances = cdist(points, points)
    return {i: np.argsort(distances[i])[:k] for i in range(len(points))}


def construct_graph_sphere(points: np.ndarray, radius: float) -> dict[int, np.ndarray]:
    """Build a fixed-radius ball neighbourhood graph."""
    distances = cdist(points, points)
    return {i: np.where(distances[i] <= radius)[0] for i in range(len(points))}


def _create_ellipsoid_params(
    eigenvalues: list[np.ndarray],
    eigenvectors: list[np.ndarray],
    scale: float,
    fixed_radii: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Build the rotated inverse-covariance matrix for each point's ellipsoid."""
    params = []
    fr = np.asarray(fixed_radii, float) if fixed_radii is not None else None
    for lam, vecs in tqdm(
        zip(eigenvalues, eigenvectors),
        total=len(eigenvalues),
        desc="Building ellipsoid parameters",
    ):
        if fr is not None:
            radii = fr * scale
        else:
            lam = np.maximum(lam, 1e-12)
            radii = np.sqrt(lam) * scale
        sigma_inv = np.diag(1.0 / np.maximum(radii ** 2, 1e-24))
        params.append(vecs @ sigma_inv @ vecs.T)
    return params


def construct_graph_ellipsoid(
    points: np.ndarray,
    eigenvalues: list[np.ndarray],
    eigenvectors: list[np.ndarray],
    scale: float,
    fixed_radii: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Build a neighbourhood graph using ellipsoidal neighbourhoods from local PCA."""
    params = _create_ellipsoid_params(eigenvalues, eigenvectors, scale,
                                      fixed_radii=fixed_radii)
    graph: dict[int, np.ndarray] = {}
    for i in tqdm(range(len(points)), desc="Constructing ellipsoid graph"):
        neighbours = [i]
        sigma = params[i]
        for j in range(len(points)):
            if i != j:
                diff = points[j] - points[i]
                if diff @ sigma @ diff <= 1.0:
                    neighbours.append(j)
        graph[i] = np.array(neighbours)
    return graph


def mahalanobis_weighted_averaging(
    graph: dict[int, np.ndarray],
    points: np.ndarray,
    ellipsoid_params: list[np.ndarray],
    sigma: float = 1.0,
) -> np.ndarray:
    """Replace each point with a Gaussian-weighted mean, weighting by Mahalanobis distance."""
    filtered = np.zeros_like(points)
    for i, neighbours in graph.items():
        nbrs = np.asarray(neighbours)
        if len(nbrs) <= 1:
            filtered[i] = points[i]
            continue
        sigma_inv_i = ellipsoid_params[i]              # (D, D)
        diffs = points[nbrs] - points[i]              # (K, D)
        # d²_j = diffs_j @ Σ⁻¹ @ diffs_j  for each j
        d2 = np.einsum("kd,de,ke->k", diffs, sigma_inv_i, diffs)   # (K,)
        w  = np.exp(-0.5 * d2 / (sigma ** 2))
        ws = w.sum()
        filtered[i] = (points[nbrs] * w[:, None]).sum(axis=0) / ws if ws > 1e-12 \
                      else points[i]
    return filtered


# ---------------------------------------------------------------------------
# Neighbourhood averaging
# ---------------------------------------------------------------------------

def neighborhood_averaging(
    graph: dict[int, np.ndarray],
    points: np.ndarray,
) -> np.ndarray:
    """Replace each point with the mean of its neighbourhood."""
    filtered = np.zeros_like(points)
    for i, neighbours in graph.items():
        filtered[i] = np.mean(points[neighbours], axis=0)
    return filtered


# ---------------------------------------------------------------------------
# Simple one-shot filter functions
# ---------------------------------------------------------------------------

def knn_topological_filter(points: np.ndarray, k: int) -> np.ndarray:
    """Denoise by averaging over k nearest neighbours."""
    graph = construct_graph_knn(points, k)
    return neighborhood_averaging(graph, points)


def spherical_topological_filter(points: np.ndarray, radius: float) -> np.ndarray:
    """Denoise by averaging within a fixed-radius ball neighbourhood."""
    graph = construct_graph_sphere(points, radius)
    return neighborhood_averaging(graph, points)


def ellipsoidal_topological_filter(
    points: np.ndarray,
    eigenvalues: list[np.ndarray],
    eigenvectors: list[np.ndarray],
    scale: float,
    method: str = "mean",
    mah_sigma: float = 1.0,
    fixed_radii: np.ndarray | None = None,
) -> np.ndarray:
    """Denoise using anisotropic ellipsoidal neighbourhoods from local PCA."""
    graph  = construct_graph_ellipsoid(points, eigenvalues, eigenvectors, scale,
                                       fixed_radii=fixed_radii)

    if method == "median":
        filtered = np.zeros_like(points)
        for i, nbrs in graph.items():
            filtered[i] = np.median(points[np.asarray(nbrs)], axis=0)
        return filtered

    params = _create_ellipsoid_params(eigenvalues, eigenvectors, scale,
                                      fixed_radii=fixed_radii)

    if method == "mahalanobis":
        return mahalanobis_weighted_averaging(graph, points, params, sigma=mah_sigma)
    return neighborhood_averaging(graph, points)  # default: mean


# ---------------------------------------------------------------------------
# Advanced aggregation utilities
# ---------------------------------------------------------------------------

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


def _tangent_weighted_mean(
    centre: np.ndarray,
    inside: np.ndarray,
    tangent: np.ndarray,
    sigma_perp: float,
    sigma_par: float,
) -> np.ndarray:
    """Gaussian-weighted mean that down-weights off-tangent neighbours."""
    v = np.asarray(tangent, float)
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return np.mean(inside, axis=0)
    v = v / nv

    diffs = inside - centre
    d_par = diffs @ v
    d_perp = diffs - np.outer(d_par, v)

    w = np.exp(
        -(np.sum(d_perp ** 2, axis=1) / (2 * sigma_perp ** 2))
        - (d_par ** 2) / (2 * sigma_par ** 2)
    )
    ws = w.sum()
    if ws < 1e-12:
        return centre
    return (inside * w[:, None]).sum(axis=0) / ws


def average_in_ellipsoid(
    centre: np.ndarray,
    ellipsoid_param: np.ndarray,
    candidates: np.ndarray,
    tree: BallTree,
    radius: float,
    method: str = "mean",
    tangent: np.ndarray | None = None,
    sigma_perp: float | None = None,
    sigma_par: float | None = None,
    cos_thresh: float | None = None,
) -> np.ndarray:
    """Aggregate points inside a single ellipsoid using the chosen averaging method."""
    idx = tree.query_radius(centre.reshape(1, -1), r=radius)[0]
    if len(idx) == 0:
        return centre

    subset = candidates[idx]
    diffs = subset - centre
    values = np.einsum("nd,dd,nd->n", diffs, ellipsoid_param, diffs)
    inside = subset[values <= 1]
    if inside.shape[0] == 0:
        return centre

    if method == "mean":
        return np.mean(inside, axis=0)

    if method == "median":
        return np.median(inside, axis=0)

    if method == "geometric_median":
        return geometric_median(inside)

    if method == "tangent_weighted_mean":
        if tangent is None:
            raise ValueError("tangent is required for tangent_weighted_mean")
        if sigma_perp is None or sigma_par is None:
            v = np.asarray(tangent, float)
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                return np.mean(inside, axis=0)
            v = v / nv
            d = inside - centre
            d_par = d @ v
            d_perp = d - np.outer(d_par, v)
            sigma_perp = np.std(np.linalg.norm(d_perp, axis=1)) + 1e-12
            sigma_par = max(np.std(np.abs(d_par)) + 1e-12, 2.0 * sigma_perp)
        return _tangent_weighted_mean(centre, inside, tangent, sigma_perp, sigma_par)

    if method in ("directional_gating_mean", "directional_gating_geomedian"):
        if tangent is None:
            raise ValueError("tangent is required for directional gating")
        v = np.asarray(tangent, float)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            return np.mean(inside, axis=0)
        v = v / nv
        thresh = cos_thresh if cos_thresh is not None else 0.5
        d = inside - centre
        cosang = (d @ v) / (np.linalg.norm(d, axis=1) + 1e-12)
        gated = inside[cosang >= thresh]
        if gated.shape[0] < 3:
            gated = inside
        return np.mean(gated, axis=0) if method == "directional_gating_mean" else geometric_median(gated)

    raise ValueError(f"Unknown method: {method!r}")


def ellipsoidal_average_all(
    centres: np.ndarray,
    ellipsoid_params: list[np.ndarray],
    radii_list: list[np.ndarray],
    all_points: np.ndarray,
    tree: BallTree,
    tangents: np.ndarray | None = None,
    method: str = "geometric_median",
    sigma_perp: float | None = None,
    sigma_par: float | None = None,
    cos_thresh: float | None = None,
) -> np.ndarray:
    """Apply ellipsoidal averaging to every point in the cloud."""
    filtered = np.zeros_like(centres)
    for i in tqdm(range(len(centres)), desc="Ellipsoidal averaging"):
        filtered[i] = average_in_ellipsoid(
            centres[i],
            ellipsoid_params[i],
            all_points,
            tree,
            radius=np.max(radii_list[i]),
            method=method,
            tangent=tangents[i] if tangents is not None else None,
            sigma_perp=sigma_perp,
            sigma_par=sigma_par,
            cos_thresh=cos_thresh,
        )
    return filtered


def spherical_average_all(
    points: np.ndarray,
    radius: float,
    tree: BallTree,
    method: str = "geometric_median",
) -> np.ndarray:
    """Apply spherical neighbourhood averaging to every point."""
    filtered = np.zeros_like(points)
    for i in tqdm(range(len(points)), desc="Spherical averaging"):
        idx = tree.query_radius(points[i].reshape(1, -1), r=radius)[0]
        if len(idx) == 0:
            filtered[i] = points[i]
        elif method == "mean":
            filtered[i] = np.mean(points[idx], axis=0)
        else:
            filtered[i] = geometric_median(points[idx])
    return filtered
