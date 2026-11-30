"""Turn matplotlib figures into small GIFs that still look sharp on GitHub."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def fig_to_rgb(fig) -> np.ndarray:
    """Grab the pixels of a matplotlib figure.

    Text is checked first. A GIF frame is the canvas itself, so a title that
    sticks out of the figure is cut off in the file.
    """
    from sippkit.layout import assert_text_fits

    assert_text_fits(fig)
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buffer = np.asarray(fig.canvas.buffer_rgba())
    image = np.array(buffer.reshape(height, width, 4)[..., :3])
    return image


def save_gif(
    frames: list[np.ndarray],
    path: str | Path,
    fps: int = 12,
    max_width: int = 640,
) -> Path:
    """Write an optimized looping GIF. Frames are RGB uint8 arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images: list[Image.Image] = []
    for frame in frames:
        image = Image.fromarray(np.ascontiguousarray(frame), mode="RGB")
        if image.width > max_width:
            height = max(1, int(image.height * max_width / image.width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        images.append(image)
    # One shared palette keeps flat teaching colors from flickering.
    palette = images[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    quantized = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
        disposal=2,
    )
    return path
