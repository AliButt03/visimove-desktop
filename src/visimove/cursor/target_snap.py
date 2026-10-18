"""Snap a dwell click to the nearest clickable UI element (Windows UI Automation).

Webcam gaze is ~100-250 px accurate even in the best published systems (WebGazer), and this
project measured ~150-300 px. Commercial eye-control software makes that usable with
"snap-to-item": the selection goes to the nearest real target instead of the raw gaze point.
Element lookup runs only when a dwell fires, so tracking speed is unaffected.
"""

from __future__ import annotations

from math import hypot
from typing import Callable

Rect = tuple[int, int, int, int]  # left, top, right, bottom
ElementAt = Callable[[int, int], "tuple[str, Rect] | None"]

CLICKABLE_TYPES = frozenset(
    {
        "ButtonControl", "SplitButtonControl", "MenuItemControl", "ListItemControl", "TreeItemControl",
        "TabItemControl", "HyperlinkControl", "CheckBoxControl", "RadioButtonControl", "ComboBoxControl",
        "EditControl", "DataItemControl", "MenuBarControl",
    }
)


def snap_point(x: int, y: int, radius: int, element_at: ElementAt, grid: int = 5) -> tuple[int, int]:
    """Return the centre of the nearest clickable element within ``radius`` px, else (x, y)."""
    best: tuple[float, float, Rect] | None = None
    step = 2 * radius / max(grid - 1, 1)
    for row in range(grid):
        for col in range(grid):
            px, py = round(x - radius + col * step), round(y - radius + row * step)
            if hypot(px - x, py - y) > radius:
                continue
            found = element_at(px, py)
            if found is None or found[0] not in CLICKABLE_TYPES:
                continue
            left, top, right, bottom = found[1]
            if right - left <= 0 or bottom - top <= 0:
                continue
            # Distance from the gaze point to the element's rectangle (0 when inside); prefer
            # the smaller element on ties so a list item wins over its whole list.
            dx = max(left - x, 0, x - right)
            dy = max(top - y, 0, y - bottom)
            key = (hypot(dx, dy), (right - left) * (bottom - top), found[1])
            if best is None or key[:2] < best[:2]:
                best = key
    if best is None:
        return x, y
    left, top, right, bottom = best[2]
    return (left + right) // 2, (top + bottom) // 2


def uia_element_at() -> ElementAt | None:
    """Element lookup through Windows UI Automation, or None when unavailable."""
    try:
        import uiautomation as auto
    except ImportError:
        return None

    def element_at(px: int, py: int) -> tuple[str, Rect] | None:
        try:
            control = auto.ControlFromPoint(px, py)
        except Exception:
            return None
        if control is None:
            return None
        rect = control.BoundingRectangle
        return control.ControlTypeName, (rect.left, rect.top, rect.right, rect.bottom)

    element_at(0, 0)  # warm up COM (~0.5 s on first call) at startup instead of on the first click
    return element_at
