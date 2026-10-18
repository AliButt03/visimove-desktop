from __future__ import annotations

from dataclasses import dataclass, field
from math import dist
from time import perf_counter
from typing import Any, Sequence

from visimove.blink.base_blink_model import BlinkResult, empty_blink_result
from visimove.types import Frame


# MediaPipe FaceMesh / FaceLandmarker indices in EAR order: p1 (outer corner),
# p2, p3 (upper lid), p4 (inner corner), p5, p6 (lower lid).
LEFT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class EarBlinkModelConfig:
    """Eye Aspect Ratio blink detection from MediaPipe face landmarks.

    No training is needed. The open-eye EAR baseline is learned per user while the
    app runs, so the closed probability adapts to different eye shapes and camera angles.
    """

    ear_threshold: float = 0.21
    open_ratio: float = 0.90
    closed_ratio: float = 0.60
    warmup_frames: int = 15
    baseline_alpha: float = 0.02
    combine: str = "min"


def eye_aspect_ratio(points: Sequence[tuple[float, float]], indices: Sequence[int]) -> float | None:
    if len(points) <= max(indices):
        return None
    p1, p2, p3, p4, p5, p6 = (points[index] for index in indices)
    horizontal = dist(p1, p4)
    if horizontal <= 1e-6:
        return None
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * horizontal)


@dataclass
class EarBlinkModel:
    config: EarBlinkModelConfig = field(default_factory=EarBlinkModelConfig)
    _baseline: float | None = None
    _warmup: list[float] = field(default_factory=list)
    _warned_missing_landmarks: bool = False
    last_left_ear: float | None = None
    last_right_ear: float | None = None

    @property
    def baseline(self) -> float:
        if self._baseline is not None:
            return self._baseline
        # Before warmup completes, place the threshold where ear_threshold maps to the click threshold.
        midpoint = (self.config.open_ratio + self.config.closed_ratio) / 2.0
        return self.config.ear_threshold / max(midpoint, 1e-6)

    def infer(self, frame: Frame, detection: Any) -> BlinkResult:
        if not getattr(detection, "found", False):
            return empty_blink_result()
        landmarks = getattr(detection, "landmarks", None) or {}
        points = landmarks.get("points") if isinstance(landmarks, dict) else None
        if not points:
            if not self._warned_missing_landmarks:
                print(
                    "EAR blink backend needs MediaPipe face landmarks. "
                    "Use --detector-backend mediapipe with models/detection/face_landmarker.task."
                )
                self._warned_missing_landmarks = True
            return empty_blink_result()

        started = perf_counter()
        left_ear = eye_aspect_ratio(points, LEFT_EYE_EAR_INDICES)
        right_ear = eye_aspect_ratio(points, RIGHT_EYE_EAR_INDICES)
        self.last_left_ear = left_ear
        self.last_right_ear = right_ear
        if left_ear is None or right_ear is None:
            return empty_blink_result()

        left = self.closed_probability(left_ear)
        right = self.closed_probability(right_ear)
        if self.config.combine == "max":
            combined = max(left, right)
        elif self.config.combine == "mean":
            combined = (left + right) / 2.0
        else:
            combined = min(left, right)
        self._update_baseline((left_ear + right_ear) / 2.0)
        return BlinkResult(
            left_closed_probability=left,
            right_closed_probability=right,
            combined_closed_probability=combined,
            confidence=1.0,
            inference_time_ms=(perf_counter() - started) * 1000,
        )

    def closed_probability(self, ear: float) -> float:
        baseline = self.baseline
        open_ear = baseline * self.config.open_ratio
        closed_ear = baseline * self.config.closed_ratio
        span = max(open_ear - closed_ear, 1e-6)
        return float(min(1.0, max(0.0, (open_ear - ear) / span)))

    def _update_baseline(self, ear: float) -> None:
        if self._baseline is None:
            self._warmup.append(ear)
            if len(self._warmup) >= self.config.warmup_frames:
                ordered = sorted(self._warmup)
                # Upper half median: robust to blinks during warmup.
                self._baseline = ordered[int(len(ordered) * 0.75)]
                self._warmup.clear()
            return
        # Only learn from clearly open eyes so blinks never drag the baseline down.
        if ear >= self._baseline * self.config.open_ratio:
            alpha = self.config.baseline_alpha
            self._baseline = (1.0 - alpha) * self._baseline + alpha * ear
