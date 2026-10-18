"""Held-out live accuracy metrics for cursor-disabled validation runs.

The validation script shows targets that were not used for calibration and records what the
real-time pipeline would send to the cursor. These helpers turn those samples into per-target
accuracy, fixation stability, dwell feasibility, and safety-gate statistics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import hypot
from statistics import mean, median
from typing import Any, Sequence

from visimove.cursor.dwell import DwellSelector
from visimove.types import ScreenPoint


# Off-grid columns/rows: they avoid the 0.12/0.50/0.88 calibration targets and include near-edge
# positions, so the report measures held-out accuracy and edge reach rather than training fit.
VALIDATION_COLUMNS = (0.06, 0.35, 0.65, 0.94)
VALIDATION_ROWS = (0.08, 0.50, 0.92)
ROW_NAMES = ("top", "middle", "bottom")
COLUMN_NAMES = ("far-left", "left", "right", "far-right")


@dataclass(frozen=True)
class ValidationTarget:
    name: str
    x: int
    y: int


@dataclass(frozen=True)
class ValidationSample:
    timestamp: float
    smoothed_x: int
    smoothed_y: int
    raw_x: float
    raw_y: float
    face_found: bool
    safety_ok: bool
    blink_hold: bool
    domain_outside: bool
    head_drifted: bool = False
    head_shift: float | None = None
    head_scale: float | None = None

    @property
    def usable(self) -> bool:
        """True when the cursor would follow this sample (safety gates pass, no blink freeze)."""
        return self.safety_ok and not self.blink_hold


@dataclass(frozen=True)
class TargetReport:
    name: str
    target_x: int
    target_y: int
    frames: int
    usable_frames: int
    face_ratio: float
    safety_block_ratio: float
    blink_hold_ratio: float
    domain_outside_ratio: float
    head_drift_ratio: float
    head_shift_median: float | None
    head_scale_median: float | None
    median_x: float | None
    median_y: float | None
    raw_median_x: float | None
    raw_median_y: float | None
    error_x_px: float | None
    error_y_px: float | None
    error_px: float | None
    jitter_rms_px: float | None
    jitter_p95_px: float | None
    hit: bool
    dwell_fired: bool
    dwell_ms: float | None
    dwell_error_px: float | None
    dwell_on_target: bool


def validation_targets(screen_width: int, screen_height: int) -> list[ValidationTarget]:
    targets: list[ValidationTarget] = []
    for row_name, row in zip(ROW_NAMES, VALIDATION_ROWS):
        for column_name, column in zip(COLUMN_NAMES, VALIDATION_COLUMNS):
            targets.append(
                ValidationTarget(
                    name=f"{row_name} {column_name}",
                    x=round(column * (screen_width - 1)),
                    y=round(row * (screen_height - 1)),
                )
            )
    return targets


def summarize_target(
    target: ValidationTarget,
    samples: Sequence[ValidationSample],
    dwell_time_ms: int,
    dwell_radius_px: int,
    hit_radius_px: float,
    dwell_anchor: str = "first",
) -> TargetReport:
    frames = len(samples)
    usable = [sample for sample in samples if sample.usable]

    median_x = median_y = raw_median_x = raw_median_y = None
    error_x = error_y = error = jitter_rms = jitter_p95 = None
    if usable:
        median_x = float(median(sample.smoothed_x for sample in usable))
        median_y = float(median(sample.smoothed_y for sample in usable))
        raw_median_x = float(median(sample.raw_x for sample in usable))
        raw_median_y = float(median(sample.raw_y for sample in usable))
        error_x = median_x - target.x
        error_y = median_y - target.y
        error = hypot(error_x, error_y)
        deviations = sorted(hypot(s.smoothed_x - median_x, s.smoothed_y - median_y) for s in usable)
        jitter_rms = (sum(d * d for d in deviations) / len(deviations)) ** 0.5
        jitter_p95 = _percentile(deviations, 0.95)

    dwell_fired, dwell_ms, dwell_point = simulate_dwell(samples, dwell_time_ms, dwell_radius_px, dwell_anchor)
    dwell_error = None if dwell_point is None else hypot(dwell_point.x - target.x, dwell_point.y - target.y)

    return TargetReport(
        name=target.name,
        target_x=target.x,
        target_y=target.y,
        frames=frames,
        usable_frames=len(usable),
        face_ratio=_ratio(samples, lambda sample: sample.face_found),
        safety_block_ratio=_ratio(samples, lambda sample: not sample.safety_ok),
        blink_hold_ratio=_ratio(samples, lambda sample: sample.blink_hold),
        domain_outside_ratio=_ratio(samples, lambda sample: sample.domain_outside),
        head_drift_ratio=_ratio(samples, lambda sample: sample.head_drifted),
        head_shift_median=_median_defined(sample.head_shift for sample in samples),
        head_scale_median=_median_defined(sample.head_scale for sample in samples),
        median_x=median_x,
        median_y=median_y,
        raw_median_x=raw_median_x,
        raw_median_y=raw_median_y,
        error_x_px=error_x,
        error_y_px=error_y,
        error_px=error,
        jitter_rms_px=jitter_rms,
        jitter_p95_px=jitter_p95,
        hit=error is not None and error <= hit_radius_px,
        dwell_fired=dwell_fired,
        dwell_ms=dwell_ms,
        dwell_error_px=dwell_error,
        dwell_on_target=dwell_error is not None and dwell_error <= hit_radius_px,
    )


def simulate_dwell(
    samples: Sequence[ValidationSample],
    dwell_time_ms: int,
    dwell_radius_px: int,
    dwell_anchor: str = "first",
) -> tuple[bool, float | None, ScreenPoint | None]:
    """Replay samples through the real DwellSelector, resetting on unusable frames like the pipeline."""
    selector = DwellSelector(dwell_time_ms=dwell_time_ms, radius_px=dwell_radius_px, anchor=dwell_anchor)
    first_timestamp = samples[0].timestamp if samples else None
    for sample in samples:
        if not sample.usable:
            selector.reset()
            continue
        point = ScreenPoint(sample.smoothed_x, sample.smoothed_y)
        if selector.update(point, timestamp=sample.timestamp):
            assert first_timestamp is not None
            return True, (sample.timestamp - first_timestamp) * 1000.0, point
    return False, None, None


def summarize_run(
    reports: Sequence[TargetReport],
    screen_width: int,
    screen_height: int,
    elapsed_seconds: float,
    processed_frames: int,
    hit_radius_px: float,
) -> dict[str, Any]:
    measured = [report for report in reports if report.error_px is not None]
    errors = [report.error_px for report in measured if report.error_px is not None]
    total_frames = sum(report.frames for report in reports)

    def weighted(attr: str) -> float:
        if not total_frames:
            return 0.0
        return sum(getattr(report, attr) * report.frames for report in reports) / total_frames

    median_xs = [report.median_x for report in measured if report.median_x is not None]
    median_ys = [report.median_y for report in measured if report.median_y is not None]
    return {
        "targets": len(reports),
        "targets_measured": len(measured),
        "hit_radius_px": hit_radius_px,
        "targets_hit": sum(1 for report in reports if report.hit),
        "dwell_fired": sum(1 for report in reports if report.dwell_fired),
        "dwell_on_target": sum(1 for report in reports if report.dwell_on_target),
        "mean_error_px": mean(errors) if errors else None,
        "median_error_px": median(errors) if errors else None,
        "max_error_px": max(errors) if errors else None,
        "mean_abs_error_x_px": _mean_abs(report.error_x_px for report in measured),
        "mean_abs_error_y_px": _mean_abs(report.error_y_px for report in measured),
        "mean_jitter_rms_px": _mean_defined(report.jitter_rms_px for report in measured),
        "reach_x_fraction": (max(median_xs) - min(median_xs)) / screen_width if median_xs else 0.0,
        "reach_y_fraction": (max(median_ys) - min(median_ys)) / screen_height if median_ys else 0.0,
        "face_ratio": weighted("face_ratio"),
        "safety_block_ratio": weighted("safety_block_ratio"),
        "blink_hold_ratio": weighted("blink_hold_ratio"),
        "domain_outside_ratio": weighted("domain_outside_ratio"),
        "head_drift_ratio": weighted("head_drift_ratio"),
        "head_shift_median": _median_defined(report.head_shift_median for report in reports),
        "head_scale_median": _median_defined(report.head_scale_median for report in reports),
        "processing_fps": processed_frames / elapsed_seconds if elapsed_seconds > 0 else 0.0,
    }


def report_to_dict(report: TargetReport) -> dict[str, Any]:
    return asdict(report)


def _ratio(samples: Sequence[ValidationSample], predicate: Any) -> float:
    if not samples:
        return 0.0
    return sum(1 for sample in samples if predicate(sample)) / len(samples)


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return float(ordered[index])


def _mean_abs(values: Any) -> float | None:
    defined = [abs(value) for value in values if value is not None]
    return mean(defined) if defined else None


def _median_defined(values: Any) -> float | None:
    defined = [value for value in values if value is not None]
    return float(median(defined)) if defined else None


def _mean_defined(values: Any) -> float | None:
    defined = [value for value in values if value is not None]
    return mean(defined) if defined else None
