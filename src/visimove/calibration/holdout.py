"""Held-out check points collected after calibration.

Calibration fit error on the training targets rewards interpolating mappers (grid, IDW) that
pass through noisy point means. Check points placed between the training targets measure how
the fitted mapping generalizes, which is what the cursor experiences. Live validation on
2026-10-14 showed in-sample quality rating IDW `good` while it was the least accurate mapper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from statistics import mean, median
from typing import Any, Sequence

from visimove.calibration.calibration_points import CalibrationPoint
from visimove.calibration.calibration_store import CalibrationSample
from visimove.calibration.mapping_model import create_mapping_model

# Midway between the 12 % / 50 % / 88 % calibration rows and columns.
HOLDOUT_NORMALIZED_POINTS = ((0.31, 0.31), (0.69, 0.31), (0.31, 0.69), (0.69, 0.69))
QUALITY_ORDER = ("good", "acceptable", "needs_review", "poor")


@dataclass(frozen=True)
class HoldoutPointResult:
    target: tuple[int, int]
    samples: int
    error_px: float


@dataclass(frozen=True)
class HoldoutEvaluation:
    model_type: str
    points: list[HoldoutPointResult] = field(default_factory=list)

    @property
    def mean_error_px(self) -> float | None:
        return mean(point.error_px for point in self.points) if self.points else None

    @property
    def max_error_px(self) -> float | None:
        return max(point.error_px for point in self.points) if self.points else None


def generate_holdout_points(screen_width: int, screen_height: int, first_index: int) -> list[CalibrationPoint]:
    return [
        CalibrationPoint(
            index=first_index + offset,
            normalized_x=x,
            normalized_y=y,
            screen_x=round(x * (screen_width - 1)),
            screen_y=round(y * (screen_height - 1)),
        )
        for offset, (x, y) in enumerate(HOLDOUT_NORMALIZED_POINTS)
    ]


def evaluate_holdout(
    model: Any,
    model_type: str,
    holdout_samples: Sequence[CalibrationSample],
    target_area: tuple[float, float, float, float],
    min_samples_per_point: int,
) -> HoldoutEvaluation:
    """Map each check point's median raw gaze and measure the error against its target.

    Predictions are clamped to the calibrated target area, as the runtime mapper does before
    edge reach. Check points with too few samples are skipped.
    """
    min_x, max_x, min_y, max_y = target_area
    grouped: dict[tuple[int, int], list[CalibrationSample]] = {}
    for sample in holdout_samples:
        grouped.setdefault(sample.target_screen, []).append(sample)
    points: list[HoldoutPointResult] = []
    for target, samples in grouped.items():
        if len(samples) < min_samples_per_point:
            continue
        raw = (median(s.raw_gaze[0] for s in samples), median(s.raw_gaze[1] for s in samples))
        prediction = model.predict(raw)
        x = min(max(prediction.x, min_x), max_x)
        y = min(max(prediction.y, min_y), max_y)
        points.append(HoldoutPointResult(target=target, samples=len(samples), error_px=hypot(x - target[0], y - target[1])))
    return HoldoutEvaluation(model_type=model_type, points=points)


def select_mapping_by_holdout(
    train_raw: list[tuple[float, float]],
    train_targets: list[tuple[float, float]],
    holdout_samples: Sequence[CalibrationSample],
    candidates: Sequence[str],
    min_samples_per_point: int,
    min_points: int,
) -> tuple[Any, HoldoutEvaluation, dict[str, float | None]] | None:
    """Fit each candidate on the training targets and keep the lowest held-out mean error.

    Returns None when too few check points are usable, so the caller can fall back.
    """
    target_area = (
        min(t[0] for t in train_targets),
        max(t[0] for t in train_targets),
        min(t[1] for t in train_targets),
        max(t[1] for t in train_targets),
    )
    best: tuple[Any, HoldoutEvaluation] | None = None
    errors: dict[str, float | None] = {}
    for candidate in candidates:
        model = create_mapping_model(candidate)
        try:
            model.fit(train_raw, train_targets)
        except (ValueError, RuntimeError):
            errors[candidate] = None
            continue
        evaluation = evaluate_holdout(model, candidate, holdout_samples, target_area, min_samples_per_point)
        errors[candidate] = evaluation.mean_error_px
        if len(evaluation.points) < min_points or evaluation.mean_error_px is None:
            continue
        if best is None or evaluation.mean_error_px < (best[1].mean_error_px or float("inf")):
            best = (model, evaluation)
    if best is None:
        return None
    return best[0], best[1], errors


def holdout_quality(mean_error_px: float, good_px: float, acceptable_px: float) -> str:
    if mean_error_px <= good_px:
        return "good"
    if mean_error_px <= acceptable_px:
        return "acceptable"
    return "poor"


def worse_quality(first: str, second: str) -> str:
    def rank(quality: str) -> int:
        return QUALITY_ORDER.index(quality) if quality in QUALITY_ORDER else len(QUALITY_ORDER) - 1

    return first if rank(first) >= rank(second) else second
