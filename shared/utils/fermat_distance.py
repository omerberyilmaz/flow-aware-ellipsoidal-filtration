"""
Fermat distance computation.
Adapted from: https://github.com/...  (intrinsicPH repo)
"""

from fermat import Fermat
from scipy.spatial import distance_matrix as scipy_distance_matrix
import numpy as np


def compute_fermat_distance(data: np.ndarray, p: float) -> np.ndarray:
    """
    Compute the sample Fermat distance matrix using Floyd-Warshall.

    The Fermat distance with exponent p upweights paths through
    dense regions, making it robust to non-uniform sampling.

    Parameters
    ----------
    data : np.ndarray, shape (n, d)
        Input point cloud.
    p : float
        Fermat exponent (p=1 → geodesic, p>1 → density-sensitive).

    Returns
    -------
    fermat_dist : np.ndarray, shape (n, n)
        Pairwise Fermat distance matrix.
    """
    distances = scipy_distance_matrix(data, data)
    fermat = Fermat(alpha=p, path_method='FW')
    fermat.fit(distances)
    return fermat.get_distances()


def compute_fermat_distance_dijkstra(data: np.ndarray, p: float, k: int) -> np.ndarray:
    """
    Compute Fermat distance using sparse Dijkstra on the k-NN graph.
    Faster for large point clouds.

    Parameters
    ----------
    data : np.ndarray, shape (n, d)
    p    : float — Fermat exponent.
    k    : int   — number of nearest neighbours for the graph.

    Returns
    -------
    fermat_dist : np.ndarray, shape (n, n)
    """
    distances = scipy_distance_matrix(data, data)
    fermat = Fermat(alpha=p, path_method='D', k=k)
    fermat.fit(distances)
    return fermat.get_distances()
