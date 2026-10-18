from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Any

PointValue = tuple[float, float] | None


@dataclass
class FixationHoldFilter:
    """Hold the cursor still while smoothed gaze wanders within ``radius_px`` of where it settled.

    Users reported the cursor "moving on its own" while they fixated. Replaying two live traces
    (2026-10-14), the cursor moved >20 px on 49-54 % of fixation frames with One Euro alone;
    a 120 px hold cut that to ~10 % for ~0.2 s extra settle time and no dwell loss.
    The hold releases once the inner output stays outside the radius for ``confirm_frames``.
    ``glide`` < 1 moves the output that fraction of the way to the anchor each frame, so a released
    hold slides to the new position instead of jumping (users asked for drag, not jumps).
    """

    inner: Any
    radius_px: float = 120.0
    confirm_frames: int = 3
    glide: float = 1.0
    _output: PointValue = None
    _anchor: PointValue = None
    _outside_count: int = 0
    _state: str = field(default="hold_idle")

    def update(self, x: float | None, y: float | None, timestamp: float) -> PointValue:
        point = self.inner.update(x, y, timestamp)
        if point is None or x is None or y is None:
            # Missing gaze: keep whatever the inner filter holds; no new evidence of movement.
            self._outside_count = 0
            self._state = "hold_missing"
            return self._output if self._output is not None else point
        if self._anchor is None:
            self._anchor = point
            self._state = "hold_tracking"
            return self._ease(point)
        if hypot(point[0] - self._anchor[0], point[1] - self._anchor[1]) <= self.radius_px:
            self._outside_count = 0
            self._state = "hold_fixation"
            return self._ease(self._anchor)
        self._outside_count += 1
        if self._outside_count >= self.confirm_frames:
            self._anchor = point
            self._state = "hold_tracking"
        else:
            self._state = "hold_confirming"
        return self._ease(self._anchor)

    def _ease(self, target: tuple[float, float]) -> tuple[float, float]:
        if self._output is None or self.glide >= 1.0:
            self._output = target
        else:
            ox, oy = self._output
            self._output = (ox + (target[0] - ox) * self.glide, oy + (target[1] - oy) * self.glide)
        return self._output

    def reset(self) -> None:
        self._anchor = None
        self._output = None
        self._outside_count = 0
        self._state = "hold_idle"
        reset = getattr(self.inner, "reset", None)
        if callable(reset):
            reset()

    def set_position(self, position: tuple[int, int] | None) -> None:
        set_position = getattr(self.inner, "set_position", None)
        if callable(set_position):
            set_position(position)
        self._anchor = None if position is None else (float(position[0]), float(position[1]))
        self._output = self._anchor
        self._outside_count = 0

    def debug_state(self) -> str:
        inner_state = getattr(self.inner, "debug_state", None)
        inner = str(inner_state()) if callable(inner_state) else "n/a"
        return f"{inner}+{self._state}"
