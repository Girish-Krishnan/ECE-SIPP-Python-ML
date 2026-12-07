"""One warm palette for every section, so the workshop feels like one course."""

from __future__ import annotations

import matplotlib.pyplot as plt

# Cream paper, ink, and the three recycling classes. Used by notebooks and hero GIFs.
CREAM = "#FFF8F0"
INK = "#1C2430"
MUTED = "#5C6B7A"
GRID = "#E7DFD4"
ACCENT = "#1F6F8B"
BELT = "#C9C1B6"
GOOD = "#2E9B4F"
BAD = "#C44536"
GOLD = "#E0A106"

CLASS_COLORS = {
    "cardboard": "#6B3E26",
    "metal": "#3D5A80",
    "plastic": "#E07B2A",
}
CLASS_ORDER = ("cardboard", "metal", "plastic")


def apply_style() -> None:
    """Matplotlib defaults: cream background, no chartjunk, readable type."""
    plt.rcParams.update(
        {
            "figure.facecolor": CREAM,
            "axes.facecolor": CREAM,
            "savefig.facecolor": CREAM,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "font.size": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
        }
    )


def color_for(label: str) -> str:
    return CLASS_COLORS.get(str(label).lower(), ACCENT)
