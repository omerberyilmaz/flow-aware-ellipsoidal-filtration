# Scale extraction helpers for gudhi SimplexTree persistence diagrams.

from __future__ import annotations

import gudhi


def _max_lifetime_interval(
    simplex_tree: gudhi.SimplexTree,
    dimension: int,
) -> tuple[float, float] | None:
    """Return the (birth, death) pair with the longest lifetime in *dimension*."""
    intervals = [
        (birth, death)
        for dim, (birth, death) in simplex_tree.persistence()
        if dim == dimension and death != float("inf")
    ]
    if not intervals:
        return None
    return max(intervals, key=lambda x: x[1] - x[0])


def extract_h0_scale(simplex_tree: gudhi.SimplexTree) -> float | None:
    """Return the death time of the longest-lived H0 feature."""
    pair = _max_lifetime_interval(simplex_tree, dimension=0)
    return pair[1] if pair is not None else None


def extract_h1_scale(simplex_tree: gudhi.SimplexTree) -> float | None:
    """Return the death time of the longest-lived H1 feature."""
    pair = _max_lifetime_interval(simplex_tree, dimension=1)
    return pair[1] if pair is not None else None


def extract_h1_midpoint(simplex_tree: gudhi.SimplexTree) -> float | None:
    """Return the midpoint (birth+death)/2 of the longest-lived H1 feature."""
    pair = _max_lifetime_interval(simplex_tree, dimension=1)
    return (pair[0] + pair[1]) / 2.0 if pair is not None else None


def extract_h1_paper_scales(
    simplex_tree: gudhi.SimplexTree,
) -> dict[str, float | None]:
    """Return the four persistence-normalised scales used in the thesis (birth, midpoint, death, post-death)."""
    pair = _max_lifetime_interval(simplex_tree, dimension=1)
    if pair is None:
        return {"birth": None, "midpoint": None, "death": None,
                "post_death": None, "death_plus_life": None}
    b, d = pair
    life = d - b
    return {
        "birth":           b,
        "midpoint":        b + life / 2.0,
        "death":           d,
        "post_death":      d + life / 2.0,   # death + life/2
        "death_plus_life": d + life,          # death + life
    }


def extract_scales(
    simplex_tree: gudhi.SimplexTree,
) -> dict[str, float | None]:
    """Return H0 death and H1 birth/death/persistence as a dict."""
    h0 = _max_lifetime_interval(simplex_tree, dimension=0)
    h1 = _max_lifetime_interval(simplex_tree, dimension=1)
    return {
        "h0_death":       h0[1] if h0 else None,
        "h1_birth":       h1[0] if h1 else None,
        "h1_death":       h1[1] if h1 else None,
        "h1_persistence": (h1[1] - h1[0]) if h1 else None,
    }
