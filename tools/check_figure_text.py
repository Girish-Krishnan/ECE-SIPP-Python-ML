"""Fail if a figure clips a title, tick, or legend.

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
    convolution_figure,
    flow_figure,
    layer_figure,
    loop_figure,
    recycle_scatter_figure,
    split_figure,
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
        _still("pipeline", flow_figure(["photo", "3 numbers", "rule", "bin"], "From a photo to a bin"))
        _still("train test", split_figure())
        _still(
            "holdout",
            split_figure(
                source="the series",
                train="earlier years\nfit here",
                test="last 2 years\nheld out",
                train_note="the model may look",
                test_note="score only after",
                title="Forecast, then look",
            ),
        )
        _still("layer", layer_figure())
        _still("convolution", convolution_figure())
        _still("rl loop", loop_figure(["see state", "push", "world moves", "reward"], "The reinforcement loop"))
        _still("feedback", loop_figure(["want upright", "error", "push cart", "measure tilt"], "Feedback control"))
        _still("fit loop", loop_figure(["guess", "measure miss", "nudge", "guess again"], "Training is a loop"))
        _still("text pipeline", flow_figure(["sentence", "tokens", "counts", "guess"], "Words become numbers"))
        _still("filter pipeline", flow_figure(["photo", "gray", "blur", "edges"], "Filters, in order"))
        _still("table to plot", flow_figure(["table", "picture", "question"], "Look before you average"))
        _still("kmeans step", flow_figure(["assign", "move center", "repeat"], "One k-means step"))
        _still("denoise idea", flow_figure(["photo", "noise", "blur back"], "Denoising, the toy version"))
        _still("project loop", flow_figure(["question", "data", "picture", "what breaks"], "A project you can defend"))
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
