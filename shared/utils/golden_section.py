import numpy as np


def golden_section_neg_stop(f, a: float = 1e-3, b: float = 1 - 1e-3, tol: float = 1e-2) -> float:
    """
    Golden-section search for the minimum of f on (a, b).

    Stops early and returns the first negative value found —
    used by the ellipsoid intersection test to confirm overlap
    as soon as possible.

    Parameters
    ----------
    f   : callable — function to minimise.
    a   : float    — lower bound.
    b   : float    — upper bound.
    tol : float    — convergence tolerance.

    Returns
    -------
    float : minimum value found, or the first negative value encountered.
    """
    gr = (np.sqrt(5) - 1) / 2

    c = b - (b - a) * gr
    d = a + (b - a) * gr
    fc, fd = f(c), f(d)

    while abs(b - a) > tol:
        if fc < 0:
            return fc
        if fd < 0:
            return fd

        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * gr
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * gr
            fd = f(d)

    return fc if fc < fd else fd
