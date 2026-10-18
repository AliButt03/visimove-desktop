from __future__ import annotations

from dataclasses import dataclass

from visimove.types import ScreenPoint


@dataclass
class GazeToggle:
    """Fires once when gaze stays on a screen rectangle for ``hold_seconds``.

    Drives the floating Pause/Resume button, so a user alone at the computer can stop the cursor
    (e.g. to read) and start it again with their eyes. It works while paused because the gaze is
    still tracked then; only the mouse stops. ``margin_px`` widens the hit area for gaze error.
    After firing, gaze must leave the area before it can fire again.
    """

    rect: tuple[int, int, int, int]  # left, top, width, height in screen pixels
    hold_seconds: float = 2.0
    margin_px: int = 80
    progress: float = 0.0
    _entered_at: float | None = None
    _armed: bool = True

    def contains(self, point: ScreenPoint) -> bool:
        left, top, width, height = self.rect
        m = self.margin_px
        return left - m <= point.x <= left + width + m and top - m <= point.y <= top + height + m

    def update(self, point: ScreenPoint | None, now: float) -> bool:
        if point is None or not self.contains(point):
            self._entered_at = None
            self._armed = True
            self.progress = 0.0
            return False
        if not self._armed:
            return False
        if self._entered_at is None:
            self._entered_at = now
        self.progress = min((now - self._entered_at) / self.hold_seconds, 1.0)
        if self.progress < 1.0:
            return False
        self._armed = False
        self._entered_at = None
        self.progress = 0.0
        return True


def top_centre_rect(screen_width: int, width: int = 440, height: int = 64, top: int = 8) -> tuple[int, int, int, int]:
    return (screen_width - width) // 2, top, width, height
