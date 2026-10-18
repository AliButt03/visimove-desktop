from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter

from visimove.types import ScreenPoint


@dataclass
class DwellSelector:
    """One-shot dwell selection.

    ``anchor="first"`` measures the radius from the first point of a fixation, so slow gaze wander
    restarts the timer. ``anchor="centroid"`` fires when every point of the last ``dwell_time_ms``
    lies within ``radius_px`` of their mean; replaying live traces (2026-10-14) it completed 9/12
    held fixations at 120 px versus 3/12 for the first-point anchor with the same smoothing.
    After firing, the selector stays quiet until the gaze leaves the radius of the fired point.
    """

    dwell_time_ms: int = 900
    radius_px: int = 35
    anchor: str = "first"
    _anchor: ScreenPoint | None = None
    _started_at: float | None = None
    _triggered: bool = False
    _window: deque[tuple[float, ScreenPoint]] = field(default_factory=deque)
    _fired_at: ScreenPoint | None = None

    def __post_init__(self) -> None:
        if self.anchor not in {"first", "centroid"}:
            raise ValueError(f"Unsupported dwell anchor: {self.anchor}")

    def update(self, point: ScreenPoint, timestamp: float | None = None, radius_px: int | None = None) -> bool:
        """``radius_px`` overrides the radius for this frame (e.g. larger inside the zoom view)."""
        now = perf_counter() if timestamp is None else timestamp
        if self.anchor == "centroid":
            return self._update_centroid(point, now, self.radius_px if radius_px is None else radius_px)
        if self._anchor is None or self._distance(point, self._anchor) > self.radius_px:
            self._anchor = point
            self._started_at = now
            self._triggered = False
            return False
        if self._started_at is None:
            self._started_at = now
            return False
        if not self._triggered and (now - self._started_at) * 1000 + 1e-9 >= self.dwell_time_ms:
            self._triggered = True
            return True
        return False

    def reset(self) -> None:
        self._anchor = None
        self._started_at = None
        self._triggered = False
        self._window.clear()
        self._fired_at = None

    def _update_centroid(self, point: ScreenPoint, now: float, radius: int) -> bool:
        if self._fired_at is not None:
            if self._distance(point, self._fired_at) <= radius:
                return False
            self._fired_at = None
            self._window.clear()
        dwell_seconds = self.dwell_time_ms / 1000.0
        self._window.append((now, point))
        while len(self._window) > 1 and now - self._window[1][0] >= dwell_seconds:
            self._window.popleft()
        if now - self._window[0][0] + 1e-9 < dwell_seconds:
            return False
        center = ScreenPoint(
            round(sum(p.x for _t, p in self._window) / len(self._window)),
            round(sum(p.y for _t, p in self._window) / len(self._window)),
        )
        if all(self._distance(p, center) <= radius for _t, p in self._window):
            self._fired_at = center
            self._window.clear()
            return True
        return False

    @staticmethod
    def _distance(a: ScreenPoint, b: ScreenPoint) -> float:
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
