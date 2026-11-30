"""Render the README hero GIFs and the stills notebooks also draw.

Run from the repo root: ``python3 tools/render_heroes.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from sippkit.anim import save_gif
from sippkit.candy import ensure_dataset
from sippkit.show import (
    arm_frames,
    belt_frames,
    candy_scatter_figure,
    cartpole_compare_frames,
    decision_region_frames,
    feature_map_figure,
    forecast_frames,
    gradient_descent_frames,
    kmeans_frames,
    learning_curve_figure,
    loss_surface_figure,
    network_frames,
    pca_frames,
    pipeline_frames,
    sentiment_figure,
    softmax_figure,
)
from sippkit.physics import hillclimb_cartpole


def save_fig(fig, path: Path):
    from sippkit.layout import assert_text_fits

    path.parent.mkdir(parents=True, exist_ok=True)
    assert_text_fits(fig, str(path))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size/1024:.0f} KB")


def save_frames(frames, path: Path, fps=10):
    save_gif(frames, path, fps=fps)
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size/1024:.0f} KB  ({len(frames)} frames)")


def main():
    ensure_dataset()
    jobs = [
        (ROOT / "0_Introduction/assets/hero.gif", lambda: belt_frames(), 8),
        (ROOT / "0_Introduction/assets/gradient_descent.gif", lambda: gradient_descent_frames(), 8),
        (ROOT / "0_Introduction/assets/decision_regions.gif", lambda: decision_region_frames(), 6),
        (ROOT / "2_Supervised_ML/assets/hero.gif", lambda: decision_region_frames(n=10), 6),
        (ROOT / "2_Supervised_ML/assets/gradient_descent.gif", lambda: gradient_descent_frames(n=14), 8),
        (ROOT / "3_Unsupervised_ML/assets/hero.gif", lambda: kmeans_frames(), 6),
        (ROOT / "3_Unsupervised_ML/assets/pca.gif", lambda: pca_frames(), 7),
        (ROOT / "4_Deep_Learning/assets/hero.gif", lambda: network_frames(), 4),
        (ROOT / "6_OpenCV/assets/hero.gif", lambda: pipeline_frames(), 2),
        (ROOT / "7_Time_Series/assets/hero.gif", lambda: forecast_frames(), 6),
        (ROOT / "8_Reinforcement_Learning/assets/hero.gif", lambda: cartpole_compare_frames(n=36), 10),
        (ROOT / "9_Robotics/assets/hero.gif", lambda: arm_frames(), 10),
        (ROOT / "9_Robotics/assets/cartpole.gif", lambda: cartpole_compare_frames(n=36), 10),
    ]
    print("animations")
    for path, builder, fps in jobs:
        save_frames(builder(), path, fps=fps)

    print("stills")
    save_fig(candy_scatter_figure(1), ROOT / "0_Introduction/assets/scatter_level1.png")
    save_fig(candy_scatter_figure(2), ROOT / "0_Introduction/assets/scatter_level2.png")
    save_fig(softmax_figure(), ROOT / "0_Introduction/assets/softmax.png")
    save_fig(loss_surface_figure(), ROOT / "0_Introduction/assets/loss_surface.png")
    save_fig(feature_map_figure(), ROOT / "4_Deep_Learning/assets/feature_maps.png")
    save_fig(sentiment_figure(), ROOT / "5_NLP/assets/hero.png")
    gains, scores = hillclimb_cartpole(generations=8, population=16)
    save_fig(
        learning_curve_figure(scores, "generation", "how long the pole stays up", "Guess-and-check learns to balance"),
        ROOT / "9_Robotics/assets/learning_curve.png",
    )
    # Foundations hero is a still mosaic built here so the folder is never empty.
    from sklearn.datasets import load_digits

    digits = load_digits()
    fig, axes = plt.subplots(2, 8, figsize=(8.4, 2.8), dpi=110, layout="constrained")
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(digits.images[i], cmap="copper")
        ax.axis("off")
    fig.suptitle("Handwritten digits, eight by eight", color="#1C2430", fontsize=14)
    save_fig(fig, ROOT / "1_Foundations/assets/hero.png")
    print("learned cartpole gains", gains.round(2), "scores", scores.astype(int))


if __name__ == "__main__":
    main()
