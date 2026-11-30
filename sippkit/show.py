"""Draw the pictures for the workshop.

Every function either returns a matplotlib figure or a list of RGB frames.
Notebooks call these so the pictures are computed, not pasted in as mysteries.
``tools/render_heroes.py`` saves the same frames into each section's ``assets/``.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge
from PIL import Image

from sippkit.anim import fig_to_rgb
from sippkit.style import ACCENT, BAD, CREAM, GOLD, GOOD, INK, MUTED, apply_style, CLASS_COLORS, CLASS_ORDER

apply_style()


def _fig(shape=(7.4, 3.6), cols: int = 1):
    apply_style()
    fig, ax = plt.subplots(1, cols, figsize=shape, dpi=110, layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.04, wspace=0.06, hspace=0.08)
    return fig, ax


def gradient_descent_frames(n: int = 18, seed: int = 0):
    """A line learning a trend, and the same walk on the error bowl."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, 36)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.45, size=x.shape)
    w, b = -0.6, 3.2
    lr = 0.12
    # Bowl over slope and intercept.
    ws = np.linspace(-1, 4.2, 70)
    bs = np.linspace(-1.2, 4.2, 70)
    WW, BB = np.meshgrid(ws, bs)
    # Vectorized MSE.
    err = (WW[None] * x[:, None, None] + BB[None] - y[:, None, None])
    bowl = np.mean(err ** 2, axis=0)

    frames = []
    for step in range(n):
        fig, axes = _fig((8.4, 3.7), cols=2)
        pred = w * x + b
        residual = pred - y
        loss = float(np.mean(residual ** 2))
        axes[0].scatter(x, y, s=18, color=ACCENT, zorder=3)
        xx = np.linspace(-2.2, 2.2, 50)
        axes[0].plot(xx, w * xx + b, color=BAD, lw=2.4)
        axes[0].plot(xx, 2 * xx + 1, color=GOOD, lw=1.4, ls="--", label="true trend")
        axes[0].set_title(f"Step {step}:  y = {w:.2f} x + {b:.2f}")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].legend(loc="upper left")

        axes[1].contourf(WW, BB, bowl, levels=16, cmap="viridis")
        axes[1].plot([2], [1], "o", color="white", ms=7, mew=0)
        axes[1].plot([w], [b], "o", color=GOLD, ms=9)
        axes[1].set_xlabel("slope w")
        axes[1].set_ylabel("intercept b")
        axes[1].set_title(f"Error bowl    MSE = {loss:.2f}")
        fig.suptitle("Gradient descent: a small step downhill, then again", color=INK)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
        dw = float(np.mean(2 * residual * x))
        db = float(np.mean(2 * residual))
        w -= lr * dw
        b -= lr * db
    return frames


def loss_surface_figure():
    """One slice of the bowl: error versus slope, with the best slope marked."""
    rng = np.random.default_rng(0)
    x = np.linspace(-2, 2, 40)
    y = 2 * x + 1 + rng.normal(0, 0.35, size=x.shape)
    slopes = np.linspace(-1, 5, 200)
    # Intercept fixed at the truth so the slice is a clean U.
    mse = [np.mean((s * x + 1 - y) ** 2) for s in slopes]
    fig, ax = _fig((6.2, 3.6))
    ax.plot(slopes, mse, color=ACCENT, lw=2.6)
    ax.axvline(2, color=GOOD, ls="--", lw=1.6, label="best slope")
    ax.scatter([2], [np.mean((2 * x + 1 - y) ** 2)], color=GOOD, s=40, zorder=3)
    ax.set_xlabel("slope w  (intercept fixed at the truth)")
    ax.set_ylabel("mean squared error")
    ax.set_title("The error bowl, from the side")
    ax.legend()
    return fig


def softmax_figure(logits=((1.0, 4.5, 0.4), (1.2, 1.4, 1.1), (5.0, 0.2, 0.4))):
    """Three guesses: sure and right, unsure, sure and wrong."""
    names = list(CLASS_ORDER)
    colors = [CLASS_COLORS[n] for n in names]
    titles = [
        "Confident and right",
        "Unsure — scores are close",
        "Confident and wrong",
    ]
    truth = 1  # reeses
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.0), dpi=110, layout="constrained")
    for col, (scores, title) in enumerate(zip(logits, titles)):
        scores = np.asarray(scores, dtype=float)
        shifted = scores - scores.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        loss = -math.log(probs[truth] + 1e-12)
        axes[0, col].bar(names, scores, color=colors)
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].set_ylabel("raw score" if col == 0 else "")
        axes[1, col].bar(names, probs, color=colors)
        axes[1, col].set_ylim(0, 1.18)
        axes[1, col].set_ylabel("probability" if col == 0 else "")
        axes[1, col].set_title(f"loss {loss:.2f}", fontsize=11)
        axes[1, col].text(
            0.5, 0.90, f"P(reeses) {probs[truth]:.0%}",
            transform=axes[1, col].transAxes, ha="center", fontsize=9, color=INK,
        )
    fig.suptitle("Softmax turns scores into percentages.\nA confident mistake is a large loss.", color=INK)
    return fig


def _pairs(level: int, source: str):
    """``center`` is what the handmade ruler sees. ``colorful`` is what we hand the model."""
    from sippkit.candy import center_means, extract_features, load_level

    paths, labels = load_level(level)
    xs, ys, cs = [], [], []
    for path in paths:
        image = np.asarray(Image.open(path).convert("RGB"))
        if source == "center":
            red, green, _blue = center_means(image)
        else:
            feats = extract_features(image)
            red, green = feats[0], feats[1]
        xs.append(red)
        ys.append(green)
        cs.append(labels[path.name])
    return np.asarray(xs), np.asarray(ys), np.asarray(cs)


def candy_scatter_figure(level: int = 1, red_max: float = 100, green_min: float = 80, source: str = "center"):
    """Red versus green. Draw the handmade thresholds on the center-box view."""
    xs, ys, labels = _pairs(level, source)
    fig, ax = _fig((7.4, 4.8))
    for name in CLASS_ORDER:
        mask = labels == name
        ax.scatter(xs[mask], ys[mask], s=28, color=CLASS_COLORS[name], label=name, zorder=3)
    if source == "center":
        ax.axvline(red_max, color=BAD, ls="--", lw=1.4, label=f"red < {red_max:.0f} → snickers")
        ax.plot([red_max, max(xs.max() + 8, red_max + 20)], [green_min, green_min], color=GOOD, ls="--", lw=1.4)
        ax.set_xlabel("center-box red")
        ax.set_ylabel("center-box green")
        ax.set_title(f"Level {level}: the handmade ruler's view")
    else:
        ax.set_xlabel("colorful-pixel red")
        ax.set_ylabel("colorful-pixel green")
        ax.set_title(f"Level {level}: color, ignoring the gray belt")
    pad = 12
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11, borderaxespad=0.2)
    return fig


def decision_region_frames(n: int = 12):
    """Watch a logistic boundary grow up around two candy classes."""
    from sklearn.linear_model import LogisticRegression

    xs, ys, labels = _pairs(2, "colorful")
    keep = np.isin(labels, ["reeses", "skittles"])
    X = np.c_[xs[keep], ys[keep]]
    y = (labels[keep] == "skittles").astype(int)
    # Replay fitting by training on a growing prefix, which reads clearly.
    order = np.random.default_rng(0).permutation(len(X))
    frames = []
    grid_x = np.linspace(X[:, 0].min() - 15, X[:, 0].max() + 15, 180)
    grid_y = np.linspace(X[:, 1].min() - 15, X[:, 1].max() + 15, 180)
    GX, GY = np.meshgrid(grid_x, grid_y)
    for step in range(n):
        take = order[: max(8, int((step + 1) / n * len(order)))]
        model = LogisticRegression(max_iter=200).fit(X[take], y[take])
        pred = model.predict_proba(np.c_[GX.ravel(), GY.ravel()])[:, 1].reshape(GX.shape)
        fig, ax = _fig((5.4, 4.4))
        ax.contourf(GX, GY, pred, levels=12, cmap="RdYlGn", alpha=0.85)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=22, color=CLASS_COLORS["reeses"], label="reeses", zorder=3)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=22, color=CLASS_COLORS["skittles"], label="skittles", zorder=3)
        ax.set_title(f"After {len(take)} photos")
        ax.set_xlabel("red")
        ax.set_ylabel("green")
        ax.legend(loc="lower left", fontsize=11, frameon=True, facecolor=CREAM, framealpha=0.92)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def kmeans_frames(n: int = 10):
    rng = np.random.default_rng(1)
    blobs = []
    centers_true = np.array([[-2, 1.2], [2.2, 1.6], [0.2, -1.8]])
    for c in centers_true:
        blobs.append(c + rng.normal(0, 0.45, size=(40, 2)))
    X = np.vstack(blobs)
    centers = np.array([[-3.0, -1.0], [3.0, -0.5], [0.0, 2.5]])
    colors = [CLASS_COLORS["snickers"], CLASS_COLORS["reeses"], CLASS_COLORS["skittles"]]
    frames = []
    for step in range(n):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        owner = dist.argmin(axis=1)
        fig, ax = _fig((5.6, 4.4))
        fig.get_layout_engine().set(rect=(0.08, 0.10, 0.84, 0.78))
        for spine in ax.spines.values():
            spine.set_linewidth(1.6)
        for k in range(3):
            pts = X[owner == k]
            ax.scatter(pts[:, 0], pts[:, 1], s=18, color=colors[k])
            ax.scatter([centers[k, 0]], [centers[k, 1]], marker="X", s=120, color=colors[k], edgecolor=INK, linewidths=0.6)
        ax.set_title(f"k-means, step {step}\ncenters walk to the middle")
        ax.margins(0.15)
        ax.set_xticks([])
        ax.set_yticks([])
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
        for k in range(3):
            if np.any(owner == k):
                centers[k] = X[owner == k].mean(axis=0)
    return frames


def pca_frames(n: int = 14):
    """Spin a cloud of digit-pictures down onto the two directions that spread them out."""
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA

    digits = load_digits()
    X = digits.data
    y = digits.target
    pcs = PCA(n_components=3).fit_transform(X)
    frames = []
    for step in range(n):
        angle = step / n * math.pi * 0.85
        # Rotate from a tilted view toward looking straight down the 3rd axis.
        flat = np.c_[
            pcs[:, 0] * math.cos(angle) + pcs[:, 2] * math.sin(angle),
            pcs[:, 1],
        ]
        fig, ax = _fig((5.4, 4.4))
        ax.scatter(flat[:, 0], flat[:, 1], c=y, cmap="tab10", s=8, alpha=0.85)
        ax.set_title("Turn the cloud until the digits separate")
        ax.set_xlabel("direction 1")
        ax.set_ylabel("direction 2")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def network_frames():
    """Light up a tiny network, layer by layer."""
    layers = [6, 4, 4, 3]
    frames = []
    for lit in range(len(layers)):
        fig, ax = _fig((7.6, 4.2))
        ax.set_xlim(-0.2, len(layers) - 0.8)
        ax.set_ylim(-1, max(layers) )
        ax.axis("off")
        xs, ys = [], []
        for i, count in enumerate(layers):
            for j in range(count):
                y = (max(layers) - count) / 2 + j
                xs.append((i, j, y))
        coords = {i: [] for i in range(len(layers))}
        for i, count in enumerate(layers):
            for j in range(count):
                y = (max(layers) - 1) / 2 + (j - (count - 1) / 2)
                coords[i].append((i, y))
        for i in range(len(layers) - 1):
            for x0, y0 in coords[i]:
                for x1, y1 in coords[i + 1]:
                    on = i < lit
                    ax.plot([x0, x1], [y0, y1], color=ACCENT if on else "#E0D8CE", lw=1.0 if on else 0.7, alpha=0.9 if on else 0.7, zorder=1)
        labels = ["6 features", "hidden", "hidden", "3 candies"]
        for i, nodes in coords.items():
            for x, y in nodes:
                on = i <= lit
                ax.add_patch(Circle((x, y), 0.16, facecolor=GOLD if on else CREAM, edgecolor=INK, lw=1.2, zorder=2))
            ax.text(i, -0.85, labels[i], ha="center", va="top", fontsize=9, color=INK)
        ax.set_title("One layer lights up, then the next")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    # Hold on the full network for a beat.
    frames.extend(frames[-1:] * 4)
    return frames


def feature_map_figure(image: np.ndarray | None = None):
    """A candy photo and three handmade filters: smooth, vertical edges, horizontal edges."""
    from sippkit.candy import load_level

    if image is None:
        paths, _ = load_level(1)
        image = np.asarray(Image.open(paths[len(paths) // 3]).convert("RGB"))
    gray = image.mean(axis=2)
    kernels = {
        "smooth": np.ones((5, 5)) / 25,
        "vertical edge": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
        "horizontal edge": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    }
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.6), dpi=110, layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("photo")
    for ax, (name, kernel) in zip(axes[1:], kernels.items()):
        response = _convolve(gray, kernel)
        ax.imshow(response, cmap="magma")
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Filters are tiny flashlights for edges and blobs", color=INK)
    return fig


def _convolve(image, kernel):
    kh, kw = kernel.shape
    pad_y, pad_x = kh // 2, kw // 2
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    out = np.zeros_like(image, dtype=float)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i : i + image.shape[0], j : j + image.shape[1]]
    return out


def pipeline_frames():
    """Photo → gray → blur → edges → cartoon. The OpenCV hour, in one strip of motion."""
    import cv2
    from sippkit.candy import render_scene

    image = np.asarray(render_scene().resize((320, 180)))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(bgr, (9, 9), 0)
    edges = cv2.Canny(gray, 80, 160)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    color = cv2.bilateralFilter(bgr, 7, 60, 60)
    cartoon = cv2.bitwise_and(color, cv2.cvtColor(cv2.bitwise_not(edges), cv2.COLOR_GRAY2BGR))
    stages = [
        ("photo", bgr),
        ("gray", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)),
        ("blur", blur),
        ("edges", edges_bgr),
        ("cartoon", cartoon),
    ]
    frames = []
    for name, frame in stages:
        canvas = frame.copy()
        cv2.putText(canvas, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(canvas, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 248, 240), 2, cv2.LINE_AA)
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        frames.append(frames[-1])
    return frames


def forecast_frames(n: int = 16):
    rng = np.random.default_rng(2)
    t = np.arange(80)
    signal = 2.0 * np.sin(t / 6) + 0.03 * t
    y = signal + rng.normal(0, 0.35, size=t.shape)
    frames = []
    for step in range(n):
        split = 40 + step
        window = y[max(0, split - 8) : split]
        guess = np.full(80 - split, window.mean())
        fig, ax = _fig((7.2, 3.5))
        ax.plot(t[:split], y[:split], color=ACCENT, lw=1.8, label="what we have seen")
        ax.plot(t[split - 1 :], np.r_[y[split - 1], guess], color=GOLD, lw=2.2, label="moving-average guess")
        ax.plot(t, signal, color=GOOD, lw=1.0, ls="--", label="hidden smooth trend")
        ax.set_title("The guess is an extension of the recent past")
        ax.set_xlabel("month")
        ax.legend(loc="upper left", fontsize=11)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def _draw_cart(ax, obs, action, color):
    from sippkit.physics import cartpole_drawing

    drawn = cartpole_drawing(obs, action)
    x0, x1, h = drawn["cart"]
    ax.add_patch(FancyBboxPatch((x0, 0), x1 - x0, h, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=color, edgecolor=INK))
    ax.plot([drawn["x"], drawn["tip"][0]], [h, drawn["tip"][1]], color=INK, lw=3, solid_capstyle="round")
    ax.add_patch(Circle(drawn["tip"], 0.08, color=GOLD))
    # Wheels
    ax.add_patch(Circle((x0 + 0.08, 0), 0.06, color=INK))
    ax.add_patch(Circle((x1 - 0.08, 0), 0.06, color=INK))
    if action is not None:
        direction = 0.35 if action == 1 else -0.35
        ax.annotate("", xy=(drawn["x"] + direction, -0.25), xytext=(drawn["x"], -0.25), arrowprops=dict(arrowstyle="->", color=BAD, lw=1.6))


def cartpole_compare_frames(n: int = 40):
    """Random pushes versus a hand-tuned controller, same starting lean."""
    from sippkit.physics import cartpole_pd, rollout_cartpole

    rng = np.random.default_rng(0)

    def random_policy(obs, rng=rng):
        return int(rng.integers(0, 2))

    random_obs, random_act, _ = rollout_cartpole(random_policy, seed=2, max_steps=n)
    pd_obs, pd_act, _ = rollout_cartpole(cartpole_pd, seed=2, max_steps=n)
    frames = []
    horizon = max(len(random_obs), len(pd_obs))
    for i in range(min(horizon, n)):
        fig, axes = _fig((8.2, 3.4), cols=2)
        panels = (
            (axes[0], random_obs, random_act, "Random pushes", BAD),
            (axes[1], pd_obs, pd_act, "Hand-tuned controller", GOOD),
        )
        for ax, observations, actions, title, color in panels:
            k = min(i, len(observations) - 1)
            action = actions[k] if k < len(actions) else None
            _draw_cart(ax, observations[k], action, color)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-0.45, 1.35)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(title)
            ax.axhline(0, color="#D9D0C4", lw=4)
        fig.suptitle("Same pole. Different rule.", color=INK)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def arm_frames(n: int = 28):
    """A two-link arm carrying a candy to the green bin."""
    from sippkit.physics import arm_fk, arm_reach

    target = (1.45, 0.62)
    history, _ = arm_reach(target, steps=n - 1)
    frames = []
    shoulder_y = 0.48
    for q in history:
        elbow, tip = arm_fk(q[0], q[1])
        fig, ax = _fig((6.2, 4.6))
        ax.set_xlim(-0.35, 2.15)
        ax.set_ylim(-0.15, 1.85)
        ax.set_aspect("equal")
        ax.axis("off")
        for x, name in ((-0.15, "snickers"), (0.6, "reeses"), (1.35, "skittles")):
            ax.add_patch(Rectangle((x, 0.0), 0.52, 0.26, facecolor=CLASS_COLORS[name], alpha=0.35, edgecolor=INK))
            ax.text(x + 0.26, 0.13, name, ha="center", va="center", fontsize=12, color=INK)
        ys = shoulder_y
        ax.plot(
            [0.1, 0.1 + elbow[0], 0.1 + tip[0]],
            [ys, ys + elbow[1], ys + tip[1]],
            color=ACCENT, lw=4, solid_capstyle="round",
        )
        ax.add_patch(Circle((0.1, ys), 0.06, color=INK))
        ax.add_patch(Circle((0.1 + elbow[0], ys + elbow[1]), 0.05, color=INK))
        ax.add_patch(Circle((0.1 + tip[0], ys + tip[1]), 0.09, color=CLASS_COLORS["skittles"], ec=INK))
        ax.scatter([0.1 + target[0]], [ys + target[1]], marker="x", s=70, color=BAD, zorder=4)
        fig.suptitle("The controller eases the arm to the bin", fontsize=14)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def belt_frames(n: int = 18):
    """Candies ride a belt into colored bins. The section 0 hero."""
    from sippkit.candy import _sprite

    sprites = {name: _sprite(name).resize((54, 54), Image.Resampling.BILINEAR) for name in CLASS_ORDER}
    frames = []
    for step in range(n):
        canvas = Image.new("RGB", (480, 220), (255, 248, 240))
        draw_belt = np.asarray(canvas).copy()
        # Belt
        draw_belt[120:175, :] = (196, 190, 182)
        for y in range(128, 175, 12):
            draw_belt[y : y + 3, :] = (176, 170, 162)
        image = Image.fromarray(draw_belt)
        from PIL import ImageDraw, ImageFont

        pen = ImageDraw.Draw(image)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        bins = [("snickers", 40), ("reeses", 190), ("skittles", 340)]
        for name, x in bins:
            pen.rounded_rectangle((x, 158, x + 100, 214), radius=8, fill=CLASS_COLORS[name], outline=INK)
            text_box = pen.textbbox((0, 0), name, font=font)
            text_w = text_box[2] - text_box[0]
            pen.text((x + (100 - text_w) / 2, 176), name, fill="white", font=font)
        progress = step / (n - 1)
        slots = [("snickers", 28), ("reeses", 168), ("skittles", 318)]
        for name, x0 in slots:
            x = int(x0 + progress * 36)
            image.paste(sprites[name], (x, 96), sprites[name])
        frames.append(np.asarray(image))
    return frames


def sentiment_figure():
    """A tiny lexicon, so the idea of sentiment is visible before any download."""
    lexicon = {
        "love": 2, "fun": 1.5, "great": 1.6, "amazing": 2,
        "hate": -2, "boring": -1.4, "terrible": -2, "bug": -0.4,
    }
    sentences = [
        "I love this lab, it is fun",
        "This bug is terrible and boring",
        "The lab is fine",
    ]
    scores = []
    for sentence in sentences:
        total = 0.0
        for word in sentence.lower().replace(",", "").split():
            total += lexicon.get(word, 0.0)
        scores.append(total)
    fig, ax = _fig((6.8, 3.4))
    colors = [GOOD if s > 0.4 else BAD if s < -0.4 else GOLD for s in scores]
    ax.barh(sentences[::-1], scores[::-1], color=colors[::-1])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("sum of word scores")
    ax.set_title("Add up the words you know")
    return fig


def learning_curve_figure(scores, xlabel, ylabel, title):
    fig, ax = _fig((6.2, 3.4))
    ax.plot(np.arange(len(scores)), scores, color=ACCENT, lw=2.4, marker="o", ms=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig
