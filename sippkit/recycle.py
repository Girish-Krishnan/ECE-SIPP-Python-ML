"""TrashNet photos for the live hour: a robot that sorts recycling.

The pictures are real phone photos from TrashNet (Gary Thung and Mindy Yang,
Stanford CS 229, 2016), resized to 128 px. The repository is MIT licensed.
Cite https://github.com/garythung/trashnet if you use them.

Level 1 is a hand-picked obvious subset (brown boxes, silver cans, colored
bottles) where a three-number rule is right. Level 2 is the whole committed
subset, where that rule falls apart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("cardboard", "metal", "plastic")
MARKERS = {"cardboard": "s", "metal": "o", "plastic": "^"}

# The handmade rule. Students edit these in the notebook.
REDNESS_MIN = 22.0
SAT_CARDBOARD = 15.0
SAT_METAL = 11.0
SHINY_MIN = 7.0
SAT_GRAY = 8.0

_IMAGE_SIZE = 128


def dataset_root(root: Path | None = None) -> Path:
    if root is None:
        root = Path(__file__).resolve().parents[1]
    return Path(root) / "0_Introduction" / "recycling"


def ensure_dataset(root: Path | None = None) -> Path:
    folder = dataset_root(root)
    if not (folder / "photos").is_dir():
        raise FileNotFoundError(
            f"Recycling photos are missing at {folder / 'photos'}. "
            "They ship with the repo; re-clone if this folder is empty."
        )
    return folder


def _read_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_level(level: int, root: Path | None = None) -> tuple[list[Path], dict[str, str]]:
    """Return image paths and a name -> class map.

    Level 1 is the obvious subset listed in ``level1.txt``.
    Level 2 is every committed photo.
    """
    folder = ensure_dataset(root)
    photos = folder / "photos"
    if level == 1:
        names = _read_list(folder / "level1.txt")
    elif level == 2:
        names = [str(path.relative_to(photos)) for path in sorted(photos.rglob("*.jpg"))]
    else:
        raise ValueError("level must be 1 or 2")
    paths = [photos / name for name in names]
    labels = {path.name: path.parent.name for path in paths}
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(missing[0])
    return paths, labels


def object_mask(image: np.ndarray) -> np.ndarray:
    """True on the object, false on the white posterboard."""
    image = np.asarray(image, dtype=np.float32)
    maximum = image.max(axis=2)
    minimum = image.min(axis=2)
    saturation = np.where(maximum > 1, (maximum - minimum) / np.maximum(maximum, 1), 0)
    white = (minimum > 190) & (saturation < 0.12)
    mask = ~white
    if mask.mean() < 0.08:
        mask = np.ones(white.shape, dtype=bool)
    return mask


def extract_features(image: np.ndarray) -> np.ndarray:
    """Three numbers a person can name: redness, saturation, shininess.

    The white posterboard is left out. Redness is mean red minus mean blue.
    Shininess is the fraction of object pixels in the brightest 8 percent.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("expected an RGB image")
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    maximum = image.max(axis=2)
    minimum = image.min(axis=2)
    saturation = np.where(maximum > 1, (maximum - minimum) / np.maximum(maximum, 1), 0)
    brightness = image.mean(axis=2)
    mask = object_mask(image)
    shiny = float((brightness[mask] > np.quantile(brightness[mask], 0.92)).mean())
    return np.array(
        [
            float(red[mask].mean() - blue[mask].mean()),
            float(saturation[mask].mean() * 100),
            shiny * 100,
        ],
        dtype=np.float32,
    )


def hand_rule(
    features,
    redness_min: float = REDNESS_MIN,
    sat_cardboard: float = SAT_CARDBOARD,
    sat_metal: float = SAT_METAL,
    shiny_min: float = SHINY_MIN,
    sat_gray: float = SAT_GRAY,
) -> str:
    """Brown and saturated is cardboard. Gray and glinty is metal. Else plastic."""
    redness, saturation, shininess = features[:3]
    if redness > redness_min and saturation > sat_cardboard:
        return "cardboard"
    if saturation < sat_metal and shininess > shiny_min:
        return "metal"
    if saturation < sat_gray:
        return "metal"
    return "plastic"


def keyed_thumbnail(path: Path, size: int = 72) -> Image.Image:
    """A small RGBA crop with the white posterboard punched out."""
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image)
    minimum = array.min(axis=2)
    maximum = array.max(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1)
    white = (minimum > 200) & (saturation < 0.12)
    alpha = np.where(white, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([array, alpha]), mode="RGBA")


def representative(kind: str, root: Path | None = None) -> Path:
    """The first Level 1 photo of a class. Used for heroes and close-ups."""
    paths, labels = load_level(1, root)
    for path in paths:
        if labels[path.name] == kind:
            return path
    raise FileNotFoundError(kind)


def render_scene(root: Path | None = None) -> Image.Image:
    """Three real items on a drawn belt. The opening picture.

    Older callers passed a NumPy random generator. The photos are fixed now,
    so that argument is ignored.
    """
    if root is not None and not isinstance(root, (str, Path)):
        root = None
    image = Image.new("RGB", (640, 320), (232, 228, 222))
    array = np.array(image)
    array[150:250, :] = (90, 92, 96)
    for row in range(160, 250, 18):
        array[row : row + 3, :] = (70, 72, 76)
    image = Image.fromarray(array)
    spots = [("cardboard", 70, 150), ("metal", 270, 145), ("plastic", 470, 150)]
    for kind, x, y in spots:
        sprite = keyed_thumbnail(representative(kind, root), 120)
        image.paste(sprite, (x, y), sprite)
    return image


def annotated_detection(path: Path | None = None, root: Path | None = None) -> Image.Image:
    """Several real items, each with one box and a label above the box."""
    from PIL import ImageDraw, ImageFont

    from sippkit.style import CLASS_COLORS

    image = Image.new("RGB", (960, 440), (236, 232, 226))
    array = np.array(image)
    array[180:340, :] = (88, 90, 94)
    for row in range(190, 340, 16):
        array[row : row + 3, :] = (68, 70, 74)
    image = Image.fromarray(array)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    spots = [
        ("plastic", 40, 150),
        ("cardboard", 230, 175),
        ("metal", 430, 145),
        ("plastic", 620, 185),
        ("cardboard", 790, 155),
    ]
    # Second plastic / cardboard use a later Level 1 photo so the belt is not five copies of one shot.
    pool = {kind: [] for kind in CLASSES}
    paths, labels = load_level(1, root)
    for photo in paths:
        pool[labels[photo.name]].append(photo)
    used = {kind: 0 for kind in CLASSES}
    draw = ImageDraw.Draw(image)
    for kind, x, y in spots:
        photo = pool[kind][used[kind] % len(pool[kind])]
        used[kind] += 1
        sprite = keyed_thumbnail(photo, 130)
        image.paste(sprite, (x, y), sprite)
        color = CLASS_COLORS[kind]
        rgb = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
        draw.rectangle((x + 8, y + 8, x + 122, y + 122), outline=rgb, width=3)
        left, top, right, bottom = draw.textbbox((0, 0), kind, font=font)
        text_w, text_h = right - left, bottom - top
        label_y = max(8, y - text_h - 16)
        draw.rounded_rectangle(
            (x + 4, label_y, x + 12 + text_w + 12, label_y + text_h + 10),
            radius=4,
            fill=rgb,
        )
        draw.text((x + 12, label_y + 2), kind, fill="white", font=font)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
    return image
