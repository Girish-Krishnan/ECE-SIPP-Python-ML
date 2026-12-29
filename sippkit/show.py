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
        axes[0].plot(xx, w * xx + b, color=ACCENT, lw=2.4)
        axes[0].plot(xx, 2 * xx + 1, color=INK, lw=1.4, ls="--", label="true trend")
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
        "Unsure, scores are close",
        "Confident and wrong",
    ]
    truth = 1  # metal, the middle class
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
            0.5, 0.90, f"P({names[truth]}) {probs[truth]:.0%}",
            transform=axes[1, col].transAxes, ha="center", fontsize=9, color=INK,
        )
    fig.suptitle("Softmax turns scores into percentages.\nA confident mistake is a large loss.", color=INK)
    return fig


def _pairs(level: int):
    """Redness and saturation, measured on the object rather than the white board."""
    from sippkit.recycle import extract_features, load_level

    paths, labels = load_level(level)
    xs, ys, cs = [], [], []
    for path in paths:
        image = np.asarray(Image.open(path).convert("RGB"))
        redness, saturation, _shiny = extract_features(image)
        xs.append(redness)
        ys.append(saturation)
        cs.append(labels[path.name])
    return np.asarray(xs), np.asarray(ys), np.asarray(cs)


def recycle_scatter_figure(level: int = 1, redness_min: float = 22, sat_cardboard: float = 15):
    """The handmade rule, drawn on redness versus saturation."""
    from sippkit.recycle import MARKERS

    xs, ys, labels = _pairs(level)
    fig, ax = _fig((7.4, 4.8))
    for name in CLASS_ORDER:
        mask = labels == name
        ax.scatter(
            xs[mask], ys[mask], s=36, marker=MARKERS[name],
            color=CLASS_COLORS[name], edgecolor=INK, linewidths=0.4, label=name, zorder=3,
        )
    ax.axvline(redness_min, color=CLASS_COLORS["cardboard"], ls="-", lw=1.6, label=f"redness > {redness_min:.0f}")
    ax.axhline(sat_cardboard, color=CLASS_COLORS["metal"], ls="--", lw=1.6, label=f"saturation > {sat_cardboard:.0f}")
    ax.set_xlabel("redness (red minus blue)")
    ax.set_ylabel("saturation")
    if level == 1:
        ax.set_title("Level 1: brown boxes sit up and to the right")
    else:
        ax.set_title("Level 2: same cuts, and now they overlap")
    pad_x = 4
    pad_y = 2
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(max(0, ys.min() - pad_y), ys.max() + pad_y)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11, borderaxespad=0.2)
    return fig


def decision_region_frames(n: int = 12):
    """Watch a logistic boundary grow around cardboard, metal, and plastic.

    Regions use the class colors at low opacity. Markers differ by shape so the
    classes stay distinct if two of the colors look similar.
    """
    from sklearn.linear_model import LogisticRegression

    from sippkit.recycle import MARKERS

    xs, ys, labels = _pairs(2)
    X = np.c_[xs, ys]
    markers = MARKERS
    order = np.random.default_rng(0).permutation(len(X))
    frames = []
    grid_x = np.linspace(X[:, 0].min() - 12, X[:, 0].max() + 12, 160)
    grid_y = np.linspace(X[:, 1].min() - 12, X[:, 1].max() + 12, 160)
    GX, GY = np.meshgrid(grid_x, grid_y)
    code = {name: index for index, name in enumerate(CLASS_ORDER)}
    for step in range(n):
        take = order[: max(12, int((step + 1) / n * len(order)))]
        model = LogisticRegression(max_iter=400).fit(X[take], labels[take])
        names = model.predict(np.c_[GX.ravel(), GY.ravel()])
        region = np.array([code[name] for name in names], dtype=float).reshape(GX.shape)
        fig, ax = _fig((6.2, 4.8))
        ax.contourf(
            GX, GY, region,
            levels=[-0.5, 0.5, 1.5, 2.5],
            colors=[CLASS_COLORS[name] for name in CLASS_ORDER],
            alpha=0.28,
        )
        seen = labels[take]
        seen_x, seen_y = X[take, 0], X[take, 1]
        for name in CLASS_ORDER:
            mask = seen == name
            ax.scatter(
                seen_x[mask], seen_y[mask],
                s=36, marker=markers[name], color=CLASS_COLORS[name],
                edgecolor=INK, linewidths=0.4, label=name, zorder=3,
            )
        ax.set_title(f"After {len(take)} photos")
        ax.set_xlabel("redness")
        ax.set_ylabel("saturation")
        ax.legend(loc="best", fontsize=11, frameon=True, facecolor=CREAM, framealpha=0.92)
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
    colors = [CLASS_COLORS[name] for name in CLASS_ORDER]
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
        fig, ax = _fig((6.4, 4.6))
        sc = ax.scatter(flat[:, 0], flat[:, 1], c=y, cmap="tab10", vmin=-0.5, vmax=9.5, s=8, alpha=0.85)
        bar = fig.colorbar(sc, ax=ax, ticks=list(range(10)), fraction=0.046, pad=0.02)
        bar.ax.set_ylabel("digit", fontsize=12)
        ax.set_title("Turn the cloud until the digits separate")
        ax.set_xlabel("direction 1")
        ax.set_ylabel("direction 2")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def network_frames():
    """Light up a tiny network, layer by layer."""
    layers = [3, 4, 4, 3]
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
        labels = ["3 numbers", "hidden", "hidden", "3 bins"]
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
    """One recycling photo and three handmade filters: smooth, vertical edges, horizontal edges."""
    from sippkit.recycle import load_level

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
        ax.imshow(response, cmap="gray")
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


def _label_frame(rgb: np.ndarray, name: str) -> np.ndarray:
    """Burn a large caption into the top-left of an RGB frame."""
    import cv2

    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 48), (255, 248, 240), -1)
    cv2.putText(canvas, name, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (28, 36, 48), 2, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def pipeline_frames():
    """Photo → gray → blur → edges → cartoon, crossfaded so the change is easy to see."""
    import cv2
    from sippkit.recycle import render_scene

    image = np.asarray(render_scene().resize((640, 360)))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    blur = cv2.GaussianBlur(bgr, (15, 15), 0)
    edges = cv2.cvtColor(cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 80, 160), cv2.COLOR_GRAY2BGR)
    color = cv2.bilateralFilter(bgr, 9, 70, 70)
    cartoon = cv2.bitwise_and(color, cv2.cvtColor(cv2.bitwise_not(cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 80, 160)), cv2.COLOR_GRAY2BGR))
    stages = [("photo", bgr), ("gray", gray), ("blur", blur), ("edges", edges), ("cartoon", cartoon)]
    frames = []
    for (name, frame), (next_name, nxt) in zip(stages, stages[1:] + [stages[-1]]):
        for blend in np.linspace(0, 1, 4, endpoint=False):
            mixed = (frame.astype(np.float32) * (1 - blend) + nxt.astype(np.float32) * blend).astype(np.uint8)
            frames.append(_label_frame(cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB), name if blend < 0.5 else next_name))
    frames.append(_label_frame(cv2.cvtColor(stages[-1][1], cv2.COLOR_BGR2RGB), "cartoon"))
    return frames


def denoise_frames(steps: int = 8):
    """Add noise to a wide photo, then pull it back. The applications hero.

    The blur is a box filter so this figure does not need OpenCV. The figure
    check runs on the lite install, which does not include it.
    """
    from scipy.ndimage import uniform_filter
    from sippkit.recycle import render_scene

    clean = np.asarray(render_scene().resize((640, 320))).astype(np.float32)
    rng = np.random.default_rng(0)
    noisy = clean.copy()
    shots: list[tuple[str, np.ndarray]] = []
    for _ in range(steps):
        noisy = noisy + rng.normal(0, 14, noisy.shape)
        shots.append(("Adding noise", np.clip(noisy, 0, 255)))
    for _ in range(steps):
        blur = uniform_filter(np.clip(noisy, 0, 255), size=(9, 9, 1))
        noisy = noisy * 0.45 + blur * 0.35 + clean * 0.20
        shots.append(("Pulling the photo back", np.clip(noisy, 0, 255)))
    frames = []
    for title, shot in shots:
        fig, ax = _fig((7.6, 4.3))
        ax.imshow(shot.astype(np.uint8))
        ax.set_title(title)
        ax.axis("off")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def projects_frames():
    """Three project cards. The Projects page has its own picture."""
    cards = [
        ("A phone camera", "Which object is this?"),
        ("A small robot", "Balance, then reach"),
        ("A sensor log", "What happens next?"),
    ]
    colors = [CLASS_COLORS["cardboard"], CLASS_COLORS["plastic"], CLASS_COLORS["metal"]]
    frames = []
    for active in range(len(cards)):
        fig, ax = _fig((7.4, 3.6))
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 1)
        ax.axis("off")
        for index, (title, subtitle) in enumerate(cards):
            ax.add_patch(FancyBboxPatch(
                (0.12 + index, 0.22), 0.76, 0.56,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=colors[index], alpha=0.95 if index == active else 0.28,
                edgecolor=INK, lw=1.4,
            ))
            ink = "white" if index == active else INK
            ax.text(0.50 + index, 0.58, title, ha="center", va="center", fontsize=13, color=ink)
            ax.text(0.50 + index, 0.40, subtitle, ha="center", va="center", fontsize=11, color=ink)
        ax.set_title("Pick one project")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    # Three cards is too short at the slowest pace save_gif will use.
    # Repeat each card so the loop lasts at least five seconds.
    lingered = []
    for frame in frames:
        lingered.extend([frame, frame, frame])
    return lingered


def kernel_frames(n: int = 10):
    """A 3×3 flashlight sliding across one recycling photo."""
    from sippkit.recycle import load_level

    paths, _labels = load_level(1)
    photo = np.asarray(Image.open(paths[36]).convert("RGB").resize((96, 96)))
    frames = []
    spots = [(row, col) for row in range(8, 70, 14) for col in range(8, 70, 18)][:n]
    for row, col in spots:
        fig, ax = _fig((5.2, 5.0))
        ax.imshow(photo)
        ax.add_patch(Rectangle((col, row), 22, 22, fill=False, edgecolor="#E0A106", lw=2.5))
        ax.set_title("A kernel is a tiny flashlight")
        ax.axis("off")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def forecast_frames(n: int = 16):
    rng = np.random.default_rng(2)
    t = np.arange(80)
    signal = 2.0 * np.sin(t / 6) + 0.03 * t
    y = signal + rng.normal(0, 0.35, size=t.shape)
    y_lo, y_hi = float(min(y.min(), signal.min()) - 0.4), float(max(y.max(), signal.max()) + 0.6)
    frames = []
    for step in range(n):
        split = 40 + step
        window = y[max(0, split - 8) : split]
        guess = np.full(80 - split, window.mean())
        fig, ax = _fig((7.2, 3.5))
        ax.plot(t[:split], y[:split], color=ACCENT, lw=1.8, label="what we have seen")
        ax.plot(t[split - 1 :], np.r_[y[split - 1], guess], color=GOLD, lw=2.2, label="moving-average guess")
        ax.plot(t, signal, color=INK, lw=1.2, ls="--", label="hidden smooth trend")
        ax.set_xlim(0, 80)
        ax.set_ylim(y_lo, y_hi)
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
        ax.annotate("", xy=(drawn["x"] + direction, -0.25), xytext=(drawn["x"], -0.25), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))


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
            (axes[0], random_obs, random_act, "Random pushes", "#3D5A80"),
            (axes[1], pd_obs, pd_act, "Hand-tuned controller", "#E07B2A"),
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


def mass_curve_figure(masses, steps, current: float | None = None):
    """Steps survived versus pole mass. Circles held. Crosses fell."""
    fig, ax = _fig((6.8, 3.6))
    held = steps >= (steps.max() - 1)
    ax.plot(masses, steps, color=ACCENT, lw=2.2, zorder=2)
    ax.scatter(masses[held], steps[held], marker="o", s=46, color=ACCENT, label="still up at 400", zorder=3)
    ax.scatter(masses[~held], steps[~held], marker="X", s=56, color="#E07B2A", label="fell", zorder=3)
    if current is not None:
        ax.axvline(current, color=INK, ls="--", lw=1.2, label=f"now {current:.2g} kg")
    ax.set_xlabel("pole mass (kg)")
    ax.set_ylabel("steps survived")
    ax.set_title("Same gains. Heavier pole.")
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1.02, 0.5))
    return fig


def mass_sweep_frames(max_draw: int = 60):
    """One pose per mass, so a GIF can sweep the slider without a widget."""
    from sippkit.physics import mass_sweep, rollout_cartpole_mass

    masses, steps = mass_sweep()
    frames = []
    for mass, score in zip(masses, steps):
        # Survivors: a pose after the lean has been caught. Failures: the step
        # the pole actually crosses the fall line, not an earlier upright frame.
        horizon = max_draw if score >= 400 else int(score) + 2
        observations, actions, _ = rollout_cartpole_mass(masspole=float(mass), max_steps=horizon)
        fig, ax = _fig((6.4, 3.5))
        action = actions[-1] if actions else None
        fell = score < 400
        pose = observations[-1]
        _draw_cart(ax, pose, action, "#E07B2A" if fell else "#3D5A80")
        # Zoom on the cart so a 12 degree fall, the simulator's limit, is visible.
        cart_x = float(np.clip(pose[0], -2.2, 2.2))
        ax.set_xlim(cart_x - 1.5, cart_x + 1.5)
        ax.set_ylim(-0.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.axhline(0, color="#D9D0C4", lw=4)
        if fell:
            limit = 12 * np.pi / 180
            pivot_y = 0.18
            for sign in (-1, 1):
                ax.plot(
                    [cart_x, cart_x + np.sin(sign * limit)],
                    [pivot_y, pivot_y + np.cos(limit)],
                    color="#1C2430", ls="--", lw=1.0, alpha=0.7,
                )
        if fell:
            seconds = score * 0.02  # CartPole-v1 updates every 0.02 s
            ending = f"fell after {score:.0f} steps ({seconds:.1f} s)"
        else:
            ending = "still up"
        ax.set_title(f"{mass:.1f} kg, {ending}")
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def arm_frames(n: int = 28):
    """A two-link arm carrying a bottle toward the plastic bin."""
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
        for x, name in ((-0.15, "cardboard"), (0.55, "metal"), (1.25, "plastic")):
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
        ax.add_patch(Circle((0.1 + tip[0], ys + tip[1]), 0.09, color=CLASS_COLORS["plastic"], ec=INK))
        ax.scatter([0.1 + target[0]], [ys + target[1]], marker="x", s=70, color=BAD, zorder=4)
        fig.suptitle("The controller eases the arm to the bin", fontsize=14)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    return frames


def belt_frames(n: int = 18):
    """Real items ride a belt into labeled bins. The section 0 hero."""
    from sippkit.recycle import photo_tile, representative

    sprites = {
        name: photo_tile(representative(name), size=78, radius=12, border=tuple(int(CLASS_COLORS[name][i : i + 2], 16) for i in (1, 3, 5)))
        for name in CLASS_ORDER
    }
    frames = []
    for step in range(n):
        canvas = Image.new("RGB", (640, 280), (255, 248, 240))
        draw_belt = np.array(canvas)
        draw_belt[168:236, :] = (196, 190, 182)
        for y in range(176, 236, 14):
            draw_belt[y : y + 3, :] = (176, 170, 162)
        image = Image.fromarray(draw_belt)
        from PIL import ImageDraw, ImageFont

        pen = ImageDraw.Draw(image)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        bins = [("cardboard", 36), ("metal", 246), ("plastic", 456)]
        for name, x in bins:
            pen.rounded_rectangle((x, 214, x + 148, 268), radius=10, fill=CLASS_COLORS[name], outline=INK)
            text_box = pen.textbbox((0, 0), name, font=font)
            text_w = text_box[2] - text_box[0]
            pen.text((x + (148 - text_w) / 2, 230), name, fill="white", font=font)
        progress = step / (n - 1)
        slots = [("cardboard", 48), ("metal", 258), ("plastic", 468)]
        for name, x0 in slots:
            x = int(x0 + progress * 28)
            image.paste(sprites[name], (x, 100), sprites[name])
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
    fig, ax = _fig((6.8, 3.6))
    colors = [GOOD if s > 0.4 else BAD if s < -0.4 else GOLD for s in scores]
    ax.barh(sentences[::-1], scores[::-1], color=colors[::-1])
    ax.axvline(0, color=INK, lw=1)
    span = max(abs(s) for s in scores) + 1.4
    ax.set_xlim(-span, span)
    for sentence, score in zip(sentences, scores):
        label = "0" if abs(score) < 1e-6 else f"{score:.1f}"
        if score > 0:
            ax.text(score + 0.12, sentence, label, va="center", ha="left", fontsize=12, color=INK)
        elif score < 0:
            ax.text(score - 0.12, sentence, label, va="center", ha="right", fontsize=12, color=INK)
        else:
            ax.text(0.18, sentence, label, va="center", ha="left", fontsize=12, color=INK)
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


def _box(ax, x, y, w, h, label, edge):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="white", edgecolor=edge, linewidth=2.0,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, color=INK)


def flow_figure(labels, title):
    """A left-to-right pipeline. Labels stay short so they fit the boxes."""
    apply_style()
    n = len(labels)
    fig, ax = plt.subplots(figsize=(2.15 * n + 0.4, 2.6), dpi=110)
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1.15)
    ax.axis("off")
    edges = [ACCENT, CLASS_COLORS["metal"], CLASS_COLORS["plastic"], GOOD, GOLD, BAD]
    for i, label in enumerate(labels):
        _box(ax, i + 0.08, 0.28, 0.78, 0.46, label, edges[i % len(edges)])
        if i < n - 1:
            ax.annotate(
                "",
                xy=(i + 1.04, 0.51),
                xytext=(i + 0.90, 0.51),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.5),
            )
    ax.set_title(title, color=INK, fontsize=13, pad=8)
    fig.tight_layout()
    return fig


def loop_figure(labels, title):
    """Four boxes in a loop: top, right, bottom, left."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    spots = [(3.4, 5.3), (6.6, 3.3), (3.4, 1.2), (0.4, 3.3)]
    edges = [ACCENT, CLASS_COLORS["plastic"], GOOD, CLASS_COLORS["metal"]]
    for (x, y), label, edge in zip(spots, labels, edges):
        _box(ax, x, y, 2.8, 1.15, label, edge)
    arrows = [
        ((6.2, 5.7), (7.6, 4.5)),
        ((7.6, 3.3), (6.2, 2.2)),
        ((3.4, 1.7), (2.0, 3.3)),
        ((2.0, 4.5), (3.4, 5.7)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    ax.set_title(title, color=INK, fontsize=13)
    fig.tight_layout()
    return fig


def split_figure(
    source="all photos",
    train="train\nthe model looks",
    test="test\nlook once",
    train_note="fit the rule here",
    test_note="score it here",
    title="Hide some photos until the end",
):
    """A source split into a training pile and a held-out pile."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=110)
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4)
    ax.axis("off")
    _box(ax, 0.3, 1.3, 2.4, 1.4, source, ACCENT)
    _box(ax, 4.0, 2.2, 2.6, 1.2, train, GOOD)
    _box(ax, 4.0, 0.4, 2.6, 1.2, test, BAD)
    ax.annotate("", xy=(4.0, 2.8), xytext=(2.7, 2.2), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    ax.annotate("", xy=(4.0, 1.0), xytext=(2.7, 1.8), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    ax.text(7.0, 2.8, train_note, color=INK, fontsize=11, va="center")
    ax.text(7.0, 1.0, test_note, color=INK, fontsize=11, va="center")
    ax.set_title(title, color=INK, fontsize=13)
    fig.tight_layout()
    return fig


def layer_figure():
    """Three inputs, a weighted sum, a ReLU bend, one output."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=110)
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    inputs = [(0.4, 3.6, "redness"), (0.4, 2.2, "saturation"), (0.4, 0.8, "shininess")]
    for x, y, label in inputs:
        _box(ax, x, y, 2.0, 0.9, label, CLASS_COLORS["metal"])
        ax.annotate("", xy=(3.3, 2.6), xytext=(2.4, y + 0.45), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    _box(ax, 3.3, 2.05, 2.2, 1.15, "weighted\nsum", ACCENT)
    ax.annotate("", xy=(6.2, 2.6), xytext=(5.5, 2.6), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    _box(ax, 6.2, 2.05, 1.6, 1.15, "ReLU\nbend", CLASS_COLORS["plastic"])
    ax.annotate("", xy=(8.5, 2.6), xytext=(7.8, 2.6), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    _box(ax, 8.5, 2.05, 1.2, 1.15, "score", GOOD)
    ax.set_title("One layer, three numbers in", color=INK, fontsize=13)
    fig.tight_layout()
    return fig


def convolution_figure():
    """A 3 by 3 window sitting on a small grid."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=110)
    fig.patch.set_facecolor(CREAM)
    grid = np.arange(36).reshape(6, 6) % 5
    axes[0].imshow(grid, cmap="copper", vmin=0, vmax=4)
    axes[0].add_patch(Rectangle((1.5, 1.5), 3, 3, fill=False, edgecolor=ACCENT, lw=2.5))
    axes[0].set_title("window on the photo")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    axes[1].imshow(kernel, cmap="coolwarm", vmin=-1, vmax=1)
    for (r, c), value in np.ndenumerate(kernel):
        axes[1].text(c, r, str(value), ha="center", va="center", color=INK, fontsize=12)
    axes[1].set_title("one edge kernel")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.suptitle("A convolution slides a tiny stamp", color=INK, fontsize=13)
    fig.tight_layout()
    return fig
