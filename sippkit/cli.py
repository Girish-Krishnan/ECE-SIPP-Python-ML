"""Shared bits for the example scripts: still image by default, camera if you ask."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def script_home(file: str) -> Path:
    return Path(file).resolve().parent


def ensure_scene(folder: Path) -> Path:
    """A recycling-belt photo scripts can read without a download or a webcam."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sample.png"
    if not path.exists():
        from PIL import Image

        from sippkit.recycle import render_scene

        image = render_scene(np.random.default_rng(1))
        image.save(path)
        image.convert("RGB").save(folder / "sample.jpg", quality=90)
    return path


def image_or_camera(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--camera", action="store_true", help="Use webcam 0 instead of a still photo.")
    parser.add_argument("--image", type=str, default="", help="Still image path. Default: assets/sample.png")
    return parser.parse_args()
