"""Synthetic candy photos for the live hour.

The real workshop photos are a 2.74 GB Kaggle set (MIT, account-gated) and are
not in this repository. These drawings keep the same lesson:

* Level 1 — one candy, sitting in the middle, steady light. A red/green rule works.
* Level 2 — the candy slides off the center and the lights change. That rule breaks.
* The color is still in the picture, so a model that looks at the whole image
  can recover.

Regenerate with ``python -m sippkit.candy`` from the repo root.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

IMAGE_SIZE = 128
N_PER_CLASS = 36
# The handmade rule only looks inside this box, in the middle of the frame.
BOX_W = 30
BOX_H = 24
CLASSES = ("snickers", "reeses", "skittles")

# Tuned so the center box on Level 1 lands on the right side of the thresholds
# red < 100 → snickers, else green > 80 → skittles, else reeses.
_FILL = {
    "snickers": (78, 46, 32, 255),
    "reeses": (206, 52, 40, 255),
    "skittles": (168, 206, 64, 255),
}


def repo_root() -> Path:
    here = Path(__file__).resolve()
    return here.parent.parent


def dataset_root(root: Path | None = None) -> Path:
    return (root or repo_root()) / "0_Introduction"


def _sprite(kind: str) -> Image.Image:
    """A chunky candy, big enough that the center box sees candy and not belt."""
    sprite = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
    if kind == "snickers":
        draw.rounded_rectangle((8, 22, 88, 74), radius=10, fill=_FILL[kind])
        draw.rectangle((14, 44, 82, 50), fill=(120, 78, 48, 255))
        draw.polygon([(10, 30), (26, 22), (22, 40)], fill=(96, 58, 40, 255))
    elif kind == "reeses":
        draw.ellipse((8, 8, 88, 88), fill=_FILL[kind])
        draw.ellipse((34, 34, 62, 62), fill=(150, 40, 36, 255))
        draw.ellipse((20, 16, 36, 28), fill=(255, 210, 180, 140))
    else:
        draw.ellipse((8, 12, 88, 84), fill=_FILL[kind])
        draw.ellipse((18, 20, 40, 36), fill=(255, 255, 255, 120))
        # A few other colors in the pile, small enough that green still wins.
        for cx, cy, col in (
            (28, 50, (210, 50, 60, 255)),
            (46, 54, (230, 180, 40, 255)),
            (62, 46, (60, 90, 200, 255)),
        ):
            draw.ellipse((cx, cy, cx + 9, cy + 9), fill=col)
    return sprite


def _belt(rng: np.random.Generator, level: int) -> Image.Image:
    size = IMAGE_SIZE
    if level == 1:
        base = np.full((size, size, 3), (188, 184, 178), np.float32)
        image = Image.fromarray(base.astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for y in range(6, size, 16):
            draw.line([(0, y), (size, y)], fill=(168, 164, 158), width=2)
        return image

    shade = np.linspace(0.86, 1.08, size, dtype=np.float32)
    base = np.array([146.0, 138.0, 130.0]) * shade[:, None, None]
    base = np.broadcast_to(base, (size, size, 3)).copy()
    base += rng.normal(0, 4, base.shape)
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for y in range(4, size, 18):
        shade = int(rng.integers(110, 150))
        draw.line([(0, y), (size, y)], fill=(shade, shade - 4, shade - 8), width=2)
    for _ in range(14):
        x, y = int(rng.integers(0, size)), int(rng.integers(0, size))
        r = int(rng.integers(2, 5))
        tone = int(rng.integers(110, 160))
        draw.ellipse((x, y, x + r, y + r), fill=(tone, tone, tone - 3))
    return image


def render_candy(
    kind: str,
    level: int,
    rng: np.random.Generator,
    center: tuple[int, int] | None = None,
) -> Image.Image:
    """Draw one photo. Level 2 moves the candy and shifts the light."""
    image = _belt(rng, level)
    sprite = _sprite(kind)
    if level == 2:
        side = int(rng.integers(50, 60))
        sprite = sprite.resize((side, side), Image.Resampling.BILINEAR)
        if rng.random() < 0.35:
            sprite = sprite.filter(ImageFilter.GaussianBlur(radius=0.6))
    if center is None:
        if level == 1:
            cx = IMAGE_SIZE // 2 + int(rng.integers(-2, 3))
            cy = IMAGE_SIZE // 2 + int(rng.integers(-2, 3))
        elif rng.random() < 0.8:
            # Park the candy in a corner. The center box then sees belt, not candy.
            cx = int(rng.choice([24, 30, 98, 104]))
            cy = int(rng.choice([24, 30, 98, 104]))
        else:
            cx = IMAGE_SIZE // 2 + int(rng.integers(-4, 5))
            cy = IMAGE_SIZE // 2 + int(rng.integers(-4, 5))
    else:
        cx, cy = center

    image.paste(sprite, (cx - sprite.width // 2, cy - sprite.height // 2), sprite)

    if level == 2:
        # Milder light than a full color cast: the candy's color is still in the
        # photo, but the center box often misses it. A decoy blotch in the
        # middle makes the handmade ruler even more confused.
        image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.88, 1.15)))
        arr = np.asarray(image).astype(np.float32)
        # A different bulb: each channel drifts a bit, so the clusters overlap.
        arr *= rng.uniform(0.76, 1.22, size=3)
        arr += rng.normal(0, 2.0, arr.shape)
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if level == 1:
        # A little natural variation so the three clusters are clouds, not dots.
        # The handmade thresholds still hold.
        arr = np.asarray(image).astype(np.float32)
        arr *= rng.uniform(0.93, 1.07, size=3)
        arr += rng.normal(0, 3.0, arr.shape)
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if level == 2:
        # A gray scuff in the middle. It fools a ruler that only looks at the
        # center, and it is not colorful enough to hide the candy itself.
        if rng.random() < 0.75:
            draw = ImageDraw.Draw(image)
            tone = int(rng.integers(140, 170))
            dust = (tone, tone - 2, tone - 4)
            bx = IMAGE_SIZE // 2 + int(rng.integers(-6, 7))
            by = IMAGE_SIZE // 2 + int(rng.integers(-6, 7))
            rad = int(rng.integers(12, 20))
            draw.ellipse((bx - rad, by - rad, bx + rad, by + rad), fill=dust)
    return image


def annotated_detection(path: Path | None = None) -> Image.Image:
    """Many candies, each with one box and a label that does not sit on its neighbor.

    Replaces the older closer photo, whose detection labels were stacked on top
    of each other.
    """
    from PIL import ImageDraw, ImageFont

    rng = np.random.default_rng(4)
    image = _belt(rng, 1).resize((960, 440), Image.Resampling.BILINEAR)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    spots = [
        ("reeses", 40, 150),
        ("snickers", 210, 200),
        ("skittles", 390, 120),
        ("reeses", 560, 210),
        ("snickers", 760, 150),
    ]
    draw = ImageDraw.Draw(image)
    fills = {
        "snickers": (107, 62, 38),
        "reeses": (224, 123, 42),
        "skittles": (60, 170, 85),
    }
    for kind, x, y in spots:
        sprite = _sprite(kind).resize((120, 120), Image.Resampling.BILINEAR)
        image.paste(sprite, (x, y), sprite)
        box = (x + 6, y + 10, x + 114, y + 112)
        color = fills[kind]
        draw.rectangle(box, outline=color, width=3)
        text = kind
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
        label_x, label_y = x + 6, max(8, y - text_h - 14)
        draw.rounded_rectangle(
            (label_x, label_y, label_x + text_w + 16, label_y + text_h + 10),
            radius=4,
            fill=color,
        )
        draw.text((label_x + 8, label_y + 2), text, fill="white", font=font)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
    return image


def render_scene(rng: np.random.Generator | None = None) -> Image.Image:
    """Several candies on one belt. The 'level 3' teaser, not a training set."""
    rng = rng or np.random.default_rng(3)
    image = _belt(rng, 1).resize((320, 180), Image.Resampling.BILINEAR)
    spots = [("snickers", 70, 100), ("reeses", 165, 78), ("skittles", 250, 110)]
    for kind, x, y in spots:
        sprite = _sprite(kind).resize((78, 78), Image.Resampling.BILINEAR)
        image.paste(sprite, (x - 39, y - 39), sprite)
    return image


def center_means(image: np.ndarray, box_w: int = BOX_W, box_h: int = BOX_H) -> np.ndarray:
    """Average red, green, blue inside the center box."""
    height, width = image.shape[:2]
    x0 = width // 2 - box_w // 2
    y0 = height // 2 - box_h // 2
    region = image[y0 : y0 + box_h, x0 : x0 + box_w]
    return region.reshape(-1, 3).mean(axis=0)


def handmade_rule(
    image: np.ndarray,
    red_max: float = 100,
    green_min: float = 80,
    box_w: int = BOX_W,
    box_h: int = BOX_H,
) -> str:
    """The live-session rule: little red → snickers, else lots of green → skittles."""
    red, green, _blue = center_means(image, box_w, box_h)
    if red < red_max:
        return "snickers"
    if green > green_min:
        return "skittles"
    return "reeses"


def extract_features(image: np.ndarray) -> np.ndarray:
    """Six numbers from the *colorful* pixels, not the gray belt.

    Averaging the whole photo lets the belt wash the candy out. We keep the
    quarter of the pixels that are furthest from gray, then record their
    average red, green, and blue, and how much those three vary.
    """
    pixels = image.reshape(-1, 3).astype(np.float32)
    saturation = pixels.max(axis=1) - pixels.min(axis=1)
    # Gray belt pixels sit below this. Candy wrappers sit above it.
    keep = saturation >= 40
    chosen = pixels[keep]
    if len(chosen) < 8:
        chosen = pixels
    return np.concatenate([chosen.mean(axis=0), chosen.std(axis=0)])


def _write_level(folder: Path, level: int, seed: int) -> None:
    image_dir = folder / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    index = 0
    for kind in CLASSES:
        for _ in range(N_PER_CLASS):
            name = f"{index:03d}_{kind}.png"
            render_candy(kind, level, rng).save(image_dir / name)
            rows.append({"image": name, "label": kind})
            index += 1
    with (folder / "labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "label"])
        writer.writeheader()
        writer.writerows(rows)


def ensure_dataset(root: Path | None = None, force: bool = False) -> Path:
    """Create Level 1 and Level 2 folders if they are not already on disk."""
    base = dataset_root(root)
    for level, seed in ((1, 11), (2, 29)):
        folder = base / f"dataset_level{level}"
        expected = N_PER_CLASS * len(CLASSES)
        have = list((folder / "images").glob("*.png")) if (folder / "images").exists() else []
        if force or len(have) != expected or not (folder / "labels.csv").exists():
            _write_level(folder, level, seed)
    scene = base / "assets" / "level3_synthetic.png"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if force or not scene.exists():
        render_scene().save(scene)
    return base


def load_level(level: int, root: Path | None = None):
    """Return ``(paths, labels)`` with labels keyed by filename."""
    ensure_dataset(root)
    folder = dataset_root(root) / f"dataset_level{level}"
    labels = {}
    with (folder / "labels.csv").open() as handle:
        for row in csv.DictReader(handle):
            labels[row["image"]] = row["label"]
    paths = sorted((folder / "images").glob("*.png"))
    return paths, labels


def accuracy_of_rule(level: int, **rule_kwargs) -> float:
    paths, labels = load_level(level)
    correct = 0
    for path in paths:
        image = np.asarray(Image.open(path).convert("RGB"))
        correct += handmade_rule(image, **rule_kwargs) == labels[path.name]
    return correct / len(paths)


def main() -> None:
    base = ensure_dataset(force=True)
    print(f"wrote dataset under {base}")
    for level in (1, 2):
        print(f"level {level} handmade rule accuracy {accuracy_of_rule(level):.1%}")
        paths, labels = load_level(level)
        # Print a few center-box colors so a human can see why the rule works.
        for kind in CLASSES:
            path = next(p for p in paths if labels[p.name] == kind)
            means = center_means(np.asarray(Image.open(path).convert("RGB")))
            print(f"  example {kind:9s} center RGB {means.round(1)}")


if __name__ == "__main__":
    main()
