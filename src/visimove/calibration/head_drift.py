"""Session-drift protection based on face position in the camera frame.

A calibration maps gaze to the screen for one seating position. Live validation on 2026-10-14
showed a profile reused 2.5 h later had 740 px mean error versus ~300 px when fresh, while the
shifted gaze stayed inside the calibrated raw domain, so the live-domain gate never fired.

Calibration stores the median face-box centre and width (as fractions of the camera frame,
so the 1280 px calibration capture and the 640 px resized runtime frame are comparable).
At runtime, a rolling median of the same measurements is compared with that baseline; when the
head has moved or changed distance too much, cursor movement and clicks are held.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot
from statistics import median
from typing import Any, Iterable


@dataclass(frozen=True)
class FacePose:
    center_x: float
    center_y: float
    size: float


@dataclass(frozen=True)
class HeadDriftConfig:
    enabled: bool = True
    max_center_shift: float = 0.08
    max_scale_change: float = 0.15
    window_size: int = 15
    min_samples: int = 5
    # Recovery needs the head back within this fraction of each limit, to avoid flicker.
    recovery_fraction: float = 0.8
    # False = warn only. Users found holds + repositioning disruptive (2026-10-15); re-centre instead.
    hold_cursor: bool = True


@dataclass(frozen=True)
class HeadDriftState:
    status: str  # "ok", "drifted", "unknown" (no samples yet) or "disabled" (no baseline)
    center_shift: float | None = None
    scale_ratio: float | None = None
    # Signed face-centre offset from the baseline in the unmirrored camera frame.
    center_dx: float = 0.0
    center_dy: float = 0.0

    @property
    def blocks_cursor(self) -> bool:
        return self.status == "drifted"


def face_pose_from_box(face_box: tuple[int, int, int, int] | None, frame_width: int, frame_height: int) -> FacePose | None:
    if face_box is None or frame_width <= 0 or frame_height <= 0:
        return None
    x, y, w, h = face_box
    if w <= 0 or h <= 0:
        return None
    return FacePose(
        center_x=(x + w / 2.0) / frame_width,
        center_y=(y + h / 2.0) / frame_height,
        size=w / frame_width,
    )


def face_touches_frame_edge(
    face_box: tuple[int, int, int, int] | None, frame_width: int, frame_height: int, margin_px: int = 2
) -> bool:
    """True when the face box reaches the frame border, i.e. part of the face is out of view.

    Landmark features include chin and jaw points; out-of-view points are guessed by MediaPipe,
    which corrupted gaze predictions and face-box drift measurements on 2026-10-14.
    """
    if face_box is None:
        return False
    x, y, w, h = face_box
    return x <= margin_px or y <= margin_px or x + w >= frame_width - margin_px or y + h >= frame_height - margin_px


def summarize_face_baseline(poses: Iterable[FacePose]) -> dict[str, float] | None:
    collected = list(poses)
    if not collected:
        return None
    return {
        "center_x": float(median(p.center_x for p in collected)),
        "center_y": float(median(p.center_y for p in collected)),
        "size": float(median(p.size for p in collected)),
        "samples": float(len(collected)),
    }


def face_baseline_from_metrics(quality_metrics: dict[str, Any] | None) -> FacePose | None:
    baseline = (quality_metrics or {}).get("face_baseline")
    if not isinstance(baseline, dict):
        return None
    try:
        pose = FacePose(float(baseline["center_x"]), float(baseline["center_y"]), float(baseline["size"]))
    except (KeyError, TypeError, ValueError):
        return None
    return pose if pose.size > 0 else None


class HeadDriftMonitor:
    def __init__(self, baseline: FacePose | None, config: HeadDriftConfig | None = None) -> None:
        self.baseline = baseline
        self.config = config or HeadDriftConfig()
        self._poses: deque[FacePose] = deque(maxlen=max(1, self.config.window_size))
        self._drifted = False

    @property
    def active(self) -> bool:
        return self.config.enabled and self.baseline is not None

    def update(self, pose: FacePose | None) -> HeadDriftState:
        if not self.active:
            return HeadDriftState("disabled")
        if pose is not None:
            self._poses.append(pose)
        if len(self._poses) < self.config.min_samples:
            return HeadDriftState("unknown")

        assert self.baseline is not None
        center_x = median(p.center_x for p in self._poses)
        center_y = median(p.center_y for p in self._poses)
        size = median(p.size for p in self._poses)
        shift = hypot(center_x - self.baseline.center_x, center_y - self.baseline.center_y)
        ratio = size / self.baseline.size
        scale_change = max(ratio, 1.0 / ratio) - 1.0 if ratio > 0 else float("inf")

        limit = self.config.recovery_fraction if self._drifted else 1.0
        self._drifted = (
            shift > self.config.max_center_shift * limit
            or scale_change > self.config.max_scale_change * limit
        )
        return HeadDriftState(
            "drifted" if self._drifted else "ok",
            center_shift=shift,
            scale_ratio=ratio,
            center_dx=center_x - self.baseline.center_x,
            center_dy=center_y - self.baseline.center_y,
        )

    def reset(self) -> None:
        self._poses.clear()
        self._drifted = False


def drift_hint(state: HeadDriftState, config: HeadDriftConfig) -> str:
    """Short user instruction for returning to the calibration position."""
    hints: list[str] = []
    ratio = state.scale_ratio
    if ratio is not None and ratio > 1.0 + config.max_scale_change:
        hints.append("lean back")
    elif ratio is not None and ratio < 1.0 / (1.0 + config.max_scale_change):
        hints.append("move closer")
    if state.center_shift is not None and state.center_shift > config.max_center_shift:
        # The camera faces the user: their own right appears on the image's left. Hints are
        # in the user's terms, matching the mirrored preview.
        before = len(hints)
        if abs(state.center_dx) >= config.max_center_shift / 2:
            hints.append("move right" if state.center_dx > 0 else "move left")
        if abs(state.center_dy) >= config.max_center_shift / 2:
            hints.append("move up" if state.center_dy > 0 else "move down")
        if len(hints) == before:
            hints.append("return to your calibration position")
    return ", ".join(hints) or "return to calibration position"


def build_head_drift_config(config: dict[str, Any]) -> HeadDriftConfig:
    return HeadDriftConfig(
        enabled=bool(config.get("head_drift_enabled", True)),
        max_center_shift=float(config.get("head_drift_max_center_shift", 0.08)),
        max_scale_change=float(config.get("head_drift_max_scale_change", 0.15)),
        window_size=int(config.get("head_drift_window_size", 15)),
        min_samples=int(config.get("head_drift_min_samples", 5)),
        recovery_fraction=float(config.get("head_drift_recovery_fraction", 0.8)),
        hold_cursor=bool(config.get("head_drift_hold_cursor", True)),
    )
