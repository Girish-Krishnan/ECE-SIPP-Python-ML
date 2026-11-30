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
    fps: int | None = None,
    max_width: int = 720,
    seconds: float = 5.0,
    hold: float = 1.5,
    colors: int = 48,
) -> Path:
    """Write a looping GIF that plays for about five seconds, then rests on the last frame.

    Pass ``fps`` only when you need a specific speed. The default paces the
    frames you handed in so a short loop does not snap back immediately.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.ascontiguousarray(frame) for frame in frames]
    if not frames:
        raise ValueError("save_gif needs at least one frame")
    if fps is None:
        fps = max(2, int(round(len(frames) / seconds)))
    hold_frames = max(1, int(round(hold * fps)))
    frames = frames + [frames[-1]] * hold_frames
    images: list[Image.Image] = []
    for frame in frames:
        image = Image.fromarray(frame, mode="RGB")
        if image.width > max_width:
            height = max(1, int(image.height * max_width / image.width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        images.append(image)
    # One shared palette keeps flat teaching colors from flickering.
    palette = images[0].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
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
