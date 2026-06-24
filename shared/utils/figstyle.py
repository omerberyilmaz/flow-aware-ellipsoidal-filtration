"""
Shared figure style constants for publication-quality plots.
"""

from pathlib import Path
import matplotlib.pyplot as plt

MM = 1 / 25.4  # inches per mm

OKABE_ITO = {
    "orange":  "#E69F00",
    "skyblue": "#56B4E9",
    "green":   "#009E73",
    "yellow":  "#F0E442",
    "blue":    "#0072B2",
    "red":     "#D55E00",
    "purple":  "#CC79A7",
    "black":   "#000000",
}

MARKERS = ["o", "s", "^", "D", "v", "P", "*"]


def fig_size_mm(w_mm: float, h_mm: float) -> tuple[float, float]:
    """Convert millimetre dimensions to inches for matplotlib figsize."""
    return (w_mm * MM, h_mm * MM)


def save_pdf(fig: plt.Figure, path: Path | str) -> None:
    """Save *fig* as a PDF and close it."""
    p = Path(path).with_suffix(".pdf")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, format="pdf", bbox_inches="tight")
    plt.close(fig)
