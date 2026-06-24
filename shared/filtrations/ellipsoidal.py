# Ellipsoidal filtration for 2D and 3D point clouds.

import numpy as np
import gudhi
from tqdm import tqdm

from shared.utils.data_processing import load_and_process_data
from shared.utils.intersection import check_intersection


def _add_edges_at_scale(
    alpha: float,
    points: np.ndarray,
    eigenvectors: np.ndarray,
    eigenvalues: np.ndarray,
    simplex_tree: gudhi.SimplexTree,
    adaptive: bool = True,
    fixed_radii: np.ndarray | None = None,
    shape_only: bool = False,
) -> gudhi.SimplexTree:
    """Add edges for all intersecting ellipsoid pairs at scale α."""
    radii_all = np.sqrt(eigenvalues)        # (n, d)
    if shape_only:
        # Normalise so major axis = 1; only aspect ratio (λ_k/λ₁) is kept.
        radii_all = radii_all / radii_all[:, 0:1]
    n = len(points)

    # Precompute covariance matrices and bounding radii for all points.
    # Covariance = V @ diag(r²) @ V.T  — no matrix inversion needed since V is orthogonal.
    r_all = alpha * radii_all if adaptive else np.tile(fixed_radii, (n, 1)) * alpha
    sigmas    = np.einsum('ndi,ni,nei->nde', eigenvectors, r_all**2, eigenvectors)  # (n,d,d)
    max_radii = np.max(r_all, axis=1)   # bounding sphere radius per point

    for i in range(n - 1):
        sigma_i   = sigmas[i]
        max_r_i   = max_radii[i]

        for j in range(i + 1, n):
            if simplex_tree.find([i, j]):
                continue                    # edge already present

            # A: bounding sphere pre-filter (cheap, dimension-independent)
            displacement = points[j] - points[i]
            if np.dot(displacement, displacement) > (max_r_i + max_radii[j]) ** 2:
                continue

            if check_intersection(sigma_i, sigmas[j], displacement):
                simplex_tree.insert([i, j], filtration=alpha)

    return simplex_tree


def ellipsoid_filtration(
    data,
    resolution: int = 10,
    max_edge_length: float = 2.5,
    adaptive: bool = True,
    N: int = 7,
    K: int | None = None,
    subset: np.ndarray | None = None,
    shrinkage: bool = False,
    shape_only: bool = False,
    combine: str = "union",
    fixed_radii: np.ndarray | None = None,
):
    """Run the ellipsoidal filtration and return simplex tree, persistence, and PCA results."""
    if fixed_radii is None:
        fixed_radii = np.array([3.0, 1.0])
    else:
        fixed_radii = np.asarray(fixed_radii, dtype=float)
    
    points, _, eigenvalues, eigenvectors = load_and_process_data(
        data, N=N, K=K, segment=None, subset=subset, shrinkage=shrinkage,
        combine=combine,
    )

    alphas = np.linspace(0.001, max_edge_length, resolution)
    simplex_tree = gudhi.SimplexTree()

    for i in range(len(points)):
        simplex_tree.insert([i], filtration=0.0)

    for alpha in tqdm(alphas, desc="Ellipsoidal filtration"):
        simplex_tree = _add_edges_at_scale(
            alpha, points, eigenvectors, eigenvalues,
            simplex_tree, adaptive=adaptive,
            fixed_radii=fixed_radii, shape_only=shape_only,
        )

    simplex_tree.expansion(2)
    simplex_tree.make_filtration_non_decreasing()
    persistence = simplex_tree.persistence()

    return simplex_tree, persistence, points, eigenvalues, eigenvectors
