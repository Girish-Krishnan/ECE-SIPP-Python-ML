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
from sippkit.recycle import annotated_detection, ensure_dataset
from sippkit.show import (
    arm_frames,
    belt_frames,
    recycle_scatter_figure,
    cartpole_compare_frames,
    decision_region_frames,
    denoise_frames,
    feature_map_figure,
    convolution_figure,
    flow_figure,
    forecast_frames,
    gradient_descent_frames,
    layer_figure,
    loop_figure,
    split_figure,
    kernel_frames,
    kmeans_frames,
    learning_curve_figure,
    mass_sweep_frames,
    loss_surface_figure,
    network_frames,
    pca_frames,
    pipeline_frames,
    projects_frames,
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


def save_frames(frames, path: Path):
    save_gif(frames, path)
    print(f"  {path.relative_to(ROOT)}  {path.stat().st_size/1024:.0f} KB  ({len(frames)} frames)")


def main():
    ensure_dataset()
    jobs = [
        (ROOT / "0_Introduction/assets/hero.gif", belt_frames),
        (ROOT / "0_Introduction/assets/gradient_descent.gif", gradient_descent_frames),
        (ROOT / "0_Introduction/assets/decision_regions.gif", decision_region_frames),
        (ROOT / "0_Introduction/assets/cnn.gif", kernel_frames),
        (ROOT / "2_Supervised_ML/assets/hero.gif", lambda: decision_region_frames(n=10)),
        (ROOT / "2_Supervised_ML/assets/gradient_descent.gif", lambda: gradient_descent_frames(n=14)),
        (ROOT / "3_Unsupervised_ML/assets/hero.gif", kmeans_frames),
        (ROOT / "3_Unsupervised_ML/assets/pca.gif", lambda: pca_frames(n=12)),
        (ROOT / "4_Deep_Learning/assets/hero.gif", network_frames),
        (ROOT / "6_OpenCV/assets/hero.gif", pipeline_frames),
        (ROOT / "7_Time_Series/assets/hero.gif", forecast_frames),
        (ROOT / "8_Reinforcement_Learning/assets/hero.gif", lambda: cartpole_compare_frames(n=28)),
        (ROOT / "9_Robotics/assets/hero.gif", arm_frames),
        (ROOT / "9_Robotics/assets/cartpole.gif", lambda: cartpole_compare_frames(n=28)),
        (ROOT / "9_Robotics/assets/mass.gif", mass_sweep_frames),
        (ROOT / "Projects/assets/hero.gif", projects_frames),
    ]
    print("animations")
    for path, builder in jobs:
        save_frames(builder(), path)
    denoise_path = ROOT / "10_Applications/assets/hero.gif"
    save_gif(denoise_frames(steps=6), denoise_path, colors=24, max_width=640)
    print(f"  {denoise_path.relative_to(ROOT)}")

    print("stills")
    save_fig(flow_figure(["photo", "3 numbers", "rule", "bin"], "From a photo to a bin"), ROOT / "0_Introduction/assets/pipeline.png")
    save_fig(split_figure(), ROOT / "0_Introduction/assets/train_test.png")
    save_fig(flow_figure(["table", "picture", "question"], "Look before you average"), ROOT / "1_Foundations/assets/table_to_plot.png")
    save_fig(loop_figure(["guess", "measure miss", "nudge", "guess again"], "Training is a loop"), ROOT / "2_Supervised_ML/assets/fit_loop.png")
    save_fig(flow_figure(["assign", "move center", "repeat"], "One k-means step"), ROOT / "3_Unsupervised_ML/assets/kmeans_step.png")
    save_fig(layer_figure(), ROOT / "4_Deep_Learning/assets/layer.png")
    save_fig(convolution_figure(), ROOT / "4_Deep_Learning/assets/convolution.png")
    save_fig(flow_figure(["sentence", "tokens", "counts", "guess"], "Words become numbers"), ROOT / "5_NLP/assets/text_pipeline.png")
    save_fig(flow_figure(["photo", "gray", "blur", "edges"], "Filters, in order"), ROOT / "6_OpenCV/assets/filter_pipeline.png")
    save_fig(
        split_figure(
            source="the series",
            train="earlier years\nfit here",
            test="last 2 years\nheld out",
            train_note="the model may look",
            test_note="score only after",
            title="Forecast, then look",
        ),
        ROOT / "7_Time_Series/assets/holdout.png",
    )
    save_fig(loop_figure(["see state", "push", "world moves", "reward"], "The reinforcement loop"), ROOT / "8_Reinforcement_Learning/assets/rl_loop.png")
    save_fig(loop_figure(["want upright", "error", "push cart", "measure tilt"], "Feedback control"), ROOT / "9_Robotics/assets/feedback.png")
    save_fig(flow_figure(["photo", "noise", "blur back"], "Denoising, the toy version"), ROOT / "10_Applications/assets/denoise_idea.png")
    save_fig(flow_figure(["question", "data", "picture", "what breaks"], "A project you can defend"), ROOT / "Projects/assets/project_loop.png")
    save_fig(recycle_scatter_figure(1), ROOT / "0_Introduction/assets/scatter_level1.png")
    save_fig(recycle_scatter_figure(2), ROOT / "0_Introduction/assets/scatter_level2.png")
    save_fig(softmax_figure(), ROOT / "0_Introduction/assets/softmax.png")
    save_fig(loss_surface_figure(), ROOT / "0_Introduction/assets/loss_surface.png")
    save_fig(feature_map_figure(), ROOT / "4_Deep_Learning/assets/feature_maps.png")
    save_fig(feature_map_figure(), ROOT / "0_Introduction/assets/feature_maps.png")
    # Trailer curve uses the same three features as the workshop notebook.
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from sklearn.model_selection import train_test_split
    from sippkit.recycle import extract_features, load_level

    paths, labels = load_level(2)
    order = sorted(paths)
    X = np.stack([extract_features(np.asarray(Image.open(p).convert("RGB"))) for p in order])
    y = np.array([labels[p.name] for p in order])
    classes = ("cardboard", "metal", "plastic")
    enc = {name: i for i, name in enumerate(classes)}
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=0, stratify=y)
    yt = torch.tensor([enc[name] for name in y])
    mu = torch.tensor(X[tr].mean(0))
    sd = torch.tensor(X[tr].std(0)).clamp(min=1e-3)
    Xt = (torch.tensor(X) - mu) / sd
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    inner, hold = train_test_split(tr, test_size=0.25, random_state=0, stratify=y[tr])
    train_acc, val_acc = [], []
    for _epoch in range(80):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net(Xt[inner]), yt[inner])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            train_acc.append(float((net(Xt[inner]).argmax(1) == yt[inner]).float().mean()))
            val_acc.append(float((net(Xt[hold]).argmax(1) == yt[hold]).float().mean()))
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=110)
    ax.plot(train_acc, label="train accuracy", color="#1F6F8B")
    ax.plot(val_acc, label="validation accuracy", color="#E0A106")
    ax.axhline(1 / 3, color="#1C2430", ls="--", lw=1.2, label="guessing, 33%")
    ax.set_ylim(0, 1.05)
    ax.set_title("Same three numbers. Not a miracle.")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, ROOT / "0_Introduction/assets/trailer_mlp.png")
    annotated_detection(ROOT / "0_Introduction/assets/level3.png")
    print("  0_Introduction/assets/level3.png")
    save_fig(sentiment_figure(), ROOT / "5_NLP/assets/hero.png")
    gains, scores = hillclimb_cartpole(generations=14, population=6, seed=7)
    save_fig(
        learning_curve_figure(scores, "generation", "steps balanced, from a lean", "Guess-and-check learns to balance"),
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
