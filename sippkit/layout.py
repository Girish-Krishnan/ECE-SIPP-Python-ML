"""Keep titles, ticks, and legends inside the frame.

Matplotlib clips text when a title is wider than the figure or when
``tight_layout`` shoves a spine against the edge. GIF frames are a raw canvas
grab, so ``bbox_inches='tight'`` never saves them. These helpers check the
drawn text instead.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


class FigureTextError(RuntimeError):
    """A title, label, or legend ran off the figure or landed on other text."""


def wrap(text: str, width: int = 40) -> str:
    """Break a long title onto short lines so it cannot run off the sides."""
    return "\n".join(textwrap.wrap(text, width=width))


def text_issues(fig, clip_pad: float = 2.0) -> list[str]:
    """Return human-readable problems for text that clips or overlaps."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = fig.bbox
    items: list[tuple[str, Bbox]] = []
    for artist in fig.findobj(match=plt.Text):
        label = artist.get_text().replace("\n", " ").strip()
        if not label or not artist.get_visible():
            continue
        # Constrained layout can leave tick labels whose axes was cleared.
        # Those ghosts are not drawn. Real titles live on the figure or an axes.
        if artist.axes is None and artist not in fig.texts:
            continue
        box = artist.get_window_extent(renderer)
        if box.width < 1 or box.height < 1:
            continue
        items.append((label, box))

    issues: list[str] = []
    for label, box in items:
        if (
            box.x0 < frame.x0 - clip_pad
            or box.y0 < frame.y0 - clip_pad
            or box.x1 > frame.x1 + clip_pad
            or box.y1 > frame.y1 + clip_pad
        ):
            issues.append(
                f"clipped {label!r} "
                f"at ({box.x0:.0f},{box.y0:.0f})-({box.x1:.0f},{box.y1:.0f}) "
                f"inside ({frame.x0:.0f},{frame.y0:.0f})-({frame.x1:.0f},{frame.y1:.0f})"
            )

    for i, (left, left_box) in enumerate(items):
        for right, right_box in items[i + 1 :]:
            overlap = Bbox.intersection(left_box, right_box)
            if overlap is None:
                continue
            if overlap.width < 3 or overlap.height < 3:
                continue
            area = overlap.width * overlap.height
            smaller = min(left_box.width * left_box.height, right_box.width * right_box.height)
            # A few pixels of anti-aliasing is not a collision. A real overlap
            # covers a noticeable share of the smaller label.
            if area < 40 or area < 0.15 * smaller:
                continue
            issues.append(f"overlap {left!r} and {right!r} ({area:.0f} px)")
    return issues


def assert_text_fits(fig, where: str = "figure") -> None:
    issues = text_issues(fig)
    if issues:
        detail = "\n".join(f"  - {item}" for item in issues)
        raise FigureTextError(f"{where} has text that will not read on a projector:\n{detail}")
