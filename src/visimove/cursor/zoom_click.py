"""Two-step zoom-to-click for imprecise gaze (as in Windows Eye Control / Tobii precise mode).

Live tests (2026-10-15) showed ~200 px gaze error against ~80-100 px icon spacing, so direct dwell
and nearest-element snapping picked neighbouring icons. The first dwell opens a full-screen,
always-on-top view of the region around the gaze, magnified ``zoom`` times; the second dwell
selects inside it, so the same gaze error becomes ``error / zoom`` px on the real screen.

With ``levels=2`` the dwell inside the first view zooms in again on that spot (cropped from the
same screenshot), so the error shrinks by ``zoom**2``: live first dwells missed by ~170 px, which
one 3x bordered view still left at ~75 px, about one icon apart (2026-10-18).
``click_buttons`` draws Left / Double / Right in the top border; dwelling on one sets the click
type for the next click, then it returns to Left.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

WINDOW = "VisiMove Zoom"


@dataclass
class ZoomClick:
    screen_width: int
    screen_height: int
    zoom: float = 4.0
    timeout_seconds: float = 8.0
    # Fraction of the screen left as a dark border round the zoom view, so magnified edge content
    # (taskbar, corners) is drawn inside the area gaze actually reaches.
    display_margin: float = 0.0
    dwell_radius_px: int | None = None  # targets are magnified, so the second dwell may wander more
    levels: int = 1
    click_buttons: bool = False
    region: tuple[int, int, int, int] | None = None  # left, top, width, height on the real screen
    opened_at: float = 0.0
    level: int = 0
    click_type: str = "left"
    _shown: bool = field(default=False, repr=False)
    _base: tuple[tuple[int, int, int, int], Any] | None = field(default=None, repr=False)
    _show_fn: Any = field(default=None, repr=False)

    @property
    def active(self) -> bool:
        return self.region is not None

    def region_for(
        self, x: int, y: int, level: int = 1, bounds: tuple[int, int, int, int] | None = None
    ) -> tuple[int, int, int, int]:
        """Region centred on the gaze, snapped to an edge the gaze is near.

        Live gaze never got below y=1289 of 1440 (2026-10-18): looking down lowers the eyelids and
        the domain gate holds the cursor. Snapping when within 3/4 of the region size of an edge
        still contains the gaze point and brings the taskbar and corners into the zoom view.
        Deeper levels stay inside ``bounds`` (the parent region).
        """
        width = round(self.screen_width / self.zoom**level)
        height = round(self.screen_height / self.zoom**level)
        left, top, bound_w, bound_h = bounds or (0, 0, self.screen_width, self.screen_height)
        return left + _snap(x - left, width, bound_w), top + _snap(y - top, height, bound_h), width, height

    def buttons(self) -> dict[str, tuple[int, int, int, int]]:
        """Click-type buttons in the top border, as display rectangles (x, y, w, h)."""
        _mx, my = self._margins()
        if not self.click_buttons or my <= 0:
            return {}
        width, height, gap = round(self.screen_width * 0.16), round(my * 0.7), round(self.screen_width * 0.02)
        left = (self.screen_width - 3 * width - 2 * gap) // 2
        top = round(my * 0.15)
        return {name: (left + i * (width + gap), top, width, height) for i, name in enumerate(("left", "double", "right"))}

    def to_screen(self, x: int, y: int) -> tuple[int, int]:
        """Map a gaze point on the full-screen zoom view back to the real screen."""
        assert self.region is not None
        left, top, width, height = self.region
        mx, my = self._margins()
        fx = (x - mx) / (self.screen_width - 2 * mx)
        fy = (y - my) / (self.screen_height - 2 * my)
        return (
            left + min(max(round(fx * width), 0), width - 1),
            top + min(max(round(fy * height), 0), height - 1),
        )

    def _margins(self) -> tuple[int, int]:
        return round(self.screen_width * self.display_margin), round(self.screen_height * self.display_margin)

    def open(self, x: int, y: int, now: float, grab: Any = None, show: Any = None) -> None:
        self.level = 1
        self.click_type = "left"
        self.region = self.region_for(x, y)
        self.opened_at = now
        left, top, width, height = self.region
        self._base = (self.region, (grab or _grab)((left, top, left + width, top + height)))
        self._show_fn = show or _show
        self._render()

    def select(self, x: int, y: int, now: float = 0.0, close: Any = None) -> tuple[str, Any]:
        """Act on a dwell in the zoom view: ("type", name) | ("zoom", None) | ("click", ((x, y), type))."""
        for name, (bx, by, bw, bh) in self.buttons().items():
            if bx <= x < bx + bw and by <= y < by + bh:
                self.click_type = name
                self.opened_at = now
                self._render()
                return "type", name
        target = self.to_screen(x, y)
        if self.level < self.levels:
            self.level += 1
            assert self.region is not None
            self.region = self.region_for(target[0], target[1], self.level, bounds=self.region)
            self.opened_at = now
            self._render()
            return "zoom", None
        kind = self.click_type
        self.cancel(close)
        return "click", (target, kind)

    def _render(self) -> None:
        assert self._base is not None and self.region is not None
        (base_left, base_top, _w, _h), image = self._base
        left, top, width, height = self.region
        if hasattr(image, "shape"):
            image = image[top - base_top:top - base_top + height, left - base_left:left - base_left + width]
        self._show_fn(image, self.screen_width, self.screen_height, *self._margins(), self.buttons(), self.click_type)
        self._shown = True

    def expired(self, now: float) -> bool:
        return self.active and now - self.opened_at >= self.timeout_seconds

    def cancel(self, close: Any = None) -> None:
        self.region = None
        self.level = 0
        self.click_type = "left"
        self._base = None
        if self._shown:
            (close or _close)()
            self._shown = False


def _snap(center: int, size: int, total: int) -> int:
    band = size * 3 // 4
    if center < band:
        return 0
    if center > total - band:
        return total - size
    return min(max(center - size // 2, 0), total - size)


def _grab(bbox: tuple[int, int, int, int]) -> Any:
    import numpy as np
    from PIL import ImageGrab

    return np.asarray(ImageGrab.grab(bbox=bbox))[:, :, ::-1]  # RGB -> BGR for OpenCV


def _show(
    image: Any,
    width: int,
    height: int,
    margin_x: int = 0,
    margin_y: int = 0,
    buttons: dict[str, tuple[int, int, int, int]] | None = None,
    selected: str = "left",
) -> None:
    import cv2
    import numpy as np

    magnified = np.full((height, width, 3), 32, dtype=np.uint8)
    magnified[margin_y:height - margin_y, margin_x:width - margin_x] = cv2.resize(
        image, (width - 2 * margin_x, height - 2 * margin_y), interpolation=cv2.INTER_LINEAR
    )
    for name, (x, y, w, h) in (buttons or {}).items():
        colour = (60, 170, 60) if name == selected else (90, 90, 90)
        cv2.rectangle(magnified, (x, y), (x + w, y + h), colour, -1)
        label = {"left": "Left click", "double": "Double click", "right": "Right click"}[name]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        cv2.putText(magnified, label, (x + (w - tw) // 2, y + (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (255, 255, 255), 3)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    cv2.imshow(WINDOW, magnified)
    cv2.waitKey(1)


def _close() -> None:
    import cv2

    try:
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)
    except cv2.error:
        pass
