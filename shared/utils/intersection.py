import numpy as np
from scipy.linalg import eigh
from shared.utils.golden_section import golden_section_neg_stop


def check_intersection(Sigma_A: np.ndarray, Sigma_B: np.ndarray, displacement: np.ndarray) -> bool:
    """
    Test whether two ellipsoids intersect using the generalised eigenvalue method.

    Two ellipsoids E_A (centred at x_i) and E_B (centred at x_j) are defined by
    their inverse covariance matrices Sigma_A and Sigma_B.  They intersect if and
    only if the scalar function

        K(s) = 1 - Σ_k  s(1-s) w_k² / (s + λ_k (1-s))

    has a non-negative minimum on (0, 1), where λ_k are the generalised
    eigenvalues of (Sigma_A, Sigma_B) and w_k = Φᵀ · displacement.

    A golden-section search is used to find that minimum efficiently.

    Parameters
    ----------
    Sigma_A     : (d, d) array — inverse covariance of ellipsoid A.
    Sigma_B     : (d, d) array — inverse covariance of ellipsoid B.
    displacement: (d,)   array — vector x_j - x_i.

    Returns
    -------
    bool : True if the ellipsoids intersect, False otherwise.
    """
    try:
        lambdas, Phi = eigh(Sigma_A, b=Sigma_B)
    except np.linalg.LinAlgError:
        return False  # degenerate ellipsoid — treat as non-intersecting

    w_squared = (Phi.T @ displacement) ** 2

    def K(s: float) -> float:
        return 1.0 - w_squared @ (s * (1 - s) / (s + lambdas * (1 - s)))

    return golden_section_neg_stop(K) >= 0
