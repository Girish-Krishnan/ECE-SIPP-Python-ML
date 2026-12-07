"""Fail if a teaching figure clips a title, tick, or legend.

Run from the repo root:

    python3 tools/check_figure_text.py

The check rebuilds the matplotlib figures in memory. It does not rewrite files.
GIF frames are included, because those are the pictures that ignore
``bbox_inches='tight'``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sippkit.layout import FigureTextError, assert_text_fits
from sippkit.show import (
    mass_curve_figure,
    mass_sweep_frames,
    recycle_scatter_figure,
    decision_region_frames,
    denoise_frames,
    feature_map_figure,
    forecast_frames,
    gradient_descent_frames,
    kernel_frames,
    kmeans_frames,
    learning_curve_figure,
    loss_surface_figure,
    network_frames,
    pca_frames,
    projects_frames,
    sentiment_figure,
    softmax_figure,
)
from sippkit.physics import hillclimb_cartpole
from sippkit.show import arm_frames, cartpole_compare_frames


def _frames(name: str, builder) -> None:
    print(f"  {name}")
    builder()


def _still(name: str, fig) -> None:
    print(f"  {name}")
    assert_text_fits(fig, name)
    import matplotlib.pyplot as plt

    plt.close(fig)


def main() -> int:
    print("checking figures")
    try:
        _frames("gradient descent", lambda: gradient_descent_frames(n=4))
        _frames("decision regions", lambda: decision_region_frames(n=3))
        _frames("k-means", kmeans_frames)
        _frames("pca", lambda: pca_frames(n=3))
        _frames("network", network_frames)
        _frames("forecast", lambda: forecast_frames(n=3))
        _frames("cart-pole", lambda: cartpole_compare_frames(n=4))
        _frames("arm", lambda: arm_frames(n=4))
        _frames("denoise", lambda: denoise_frames(steps=2))
        _frames("kernel", lambda: kernel_frames(n=2))
        _frames("projects", projects_frames)
        _frames("pole mass", lambda: mass_sweep_frames(max_draw=8))
        _still("loss surface", loss_surface_figure())
        _still("softmax", softmax_figure())
        _still("scatter level 1", recycle_scatter_figure(1))
        _still("scatter level 2", recycle_scatter_figure(2))
        _still("pole-mass curve", mass_curve_figure(
            __import__("numpy").array([0.1, 4.4, 4.6, 8.0]),
            __import__("numpy").array([400, 400, 74, 8]),
            current=4.6,
        ))
        _still("feature maps", feature_map_figure())
        _still("sentiment", sentiment_figure())
        _gains, scores = hillclimb_cartpole(generations=3, population=6)
        _still(
            "learning curve",
            learning_curve_figure(scores, "generation", "steps balanced", "Guess-and-check learns to balance"),
        )
    except FigureTextError as exc:
        print(exc)
        return 1
    print("figure text fits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
