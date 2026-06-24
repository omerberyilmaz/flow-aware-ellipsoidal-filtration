import gudhi
import numpy as np


def rips_filtration(points: np.ndarray, max_edge_length: float = 5.0):
    """Run the Vietoris–Rips filtration and return simplex tree and persistence."""
    rips_complex = gudhi.RipsComplex(points=points, max_edge_length=max_edge_length)
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=2)
    persistence = simplex_tree.persistence()
    return simplex_tree, persistence
