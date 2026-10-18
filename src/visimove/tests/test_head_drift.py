import numpy as np

from visimove.calibration.head_drift import (
    FacePose,
    HeadDriftConfig,
    HeadDriftMonitor,
    face_baseline_from_metrics,
    face_pose_from_box,
    summarize_face_baseline,
)
from visimove.calibration.live_quality import LiveTrackingQualityState
from visimove.pipeline.realtime_pipeline import RealtimePipelineConfig, RealtimeVisiMovePipeline
from visimove.types import DetectionResult

BASELINE = FacePose(center_x=0.50, center_y=0.45, size=0.25)


def _monitor(**overrides) -> HeadDriftMonitor:
    config = HeadDriftConfig(window_size=5, min_samples=3, **overrides)
    return HeadDriftMonitor(BASELINE, config)


def _feed(monitor: HeadDriftMonitor, pose: FacePose, count: int):
    state = None
    for _ in range(count):
        state = monitor.update(pose)
    return state


def test_face_pose_is_resolution_independent() -> None:
    full = face_pose_from_box((480, 200, 320, 320), 1280, 720)
    resized = face_pose_from_box((240, 100, 160, 160), 640, 360)

    assert full == resized
    assert full is not None and abs(full.center_x - 0.5) < 1e-9 and abs(full.size - 0.25) < 1e-9
    assert face_pose_from_box(None, 640, 360) is None


def test_baseline_round_trips_through_profile_metrics() -> None:
    poses = [FacePose(0.5, 0.45, 0.25), FacePose(0.52, 0.45, 0.26), FacePose(0.9, 0.9, 0.5)]
    baseline = summarize_face_baseline(poses)

    assert baseline is not None
    assert baseline["center_x"] == 0.52 and baseline["samples"] == 3
    assert face_baseline_from_metrics({"face_baseline": baseline}) == FacePose(0.52, 0.45, 0.26)
    assert face_baseline_from_metrics({}) is None
    assert face_baseline_from_metrics(None) is None


def test_small_movement_stays_ok() -> None:
    state = _feed(_monitor(), FacePose(0.53, 0.47, 0.27), 5)

    assert state.status == "ok"
    assert state.blocks_cursor is False


def test_sideways_move_and_leaning_in_are_detected() -> None:
    sideways = _feed(_monitor(), FacePose(0.62, 0.45, 0.25), 5)
    closer = _feed(_monitor(), FacePose(0.50, 0.45, 0.30), 5)
    further = _feed(_monitor(), FacePose(0.50, 0.45, 0.21), 5)

    assert sideways.status == "drifted" and sideways.blocks_cursor
    assert closer.status == "drifted"
    assert further.status == "drifted"


def test_needs_samples_before_judging_and_ignores_single_outliers() -> None:
    monitor = _monitor()

    assert monitor.update(FacePose(0.9, 0.9, 0.25)).status == "unknown"
    assert monitor.update(None).status == "unknown"
    _feed(monitor, BASELINE, 3)
    # One wild frame inside a window of good frames does not trip the median.
    assert monitor.update(FacePose(0.9, 0.9, 0.25)).status == "ok"


def test_recovery_needs_head_back_inside_tighter_limit() -> None:
    monitor = _monitor()
    assert _feed(monitor, FacePose(0.60, 0.45, 0.25), 5).status == "drifted"

    # 0.075 shift is under the 0.08 limit but over the 0.064 recovery limit: stay held.
    assert _feed(monitor, FacePose(0.575, 0.45, 0.25), 5).status == "drifted"
    assert _feed(monitor, FacePose(0.51, 0.45, 0.25), 5).status == "ok"


def test_monitor_without_baseline_or_disabled_never_blocks() -> None:
    assert HeadDriftMonitor(None).update(FacePose(0.9, 0.9, 0.5)).status == "disabled"
    disabled = HeadDriftMonitor(BASELINE, HeadDriftConfig(enabled=False))
    assert disabled.update(FacePose(0.9, 0.9, 0.5)).status == "disabled"


def _pipeline_with_monitor() -> RealtimeVisiMovePipeline:
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig(dry_run=False, cursor_enabled=True)
    pipeline.cursor = object()
    pipeline.smoother = object()
    pipeline.head_drift_monitor = _monitor()
    pipeline._head_drift = pipeline.head_drift_monitor.update(None)
    return pipeline


def test_pipeline_holds_cursor_and_smoothing_when_head_drifted() -> None:
    pipeline = _pipeline_with_monitor()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    stable = LiveTrackingQualityState(
        quality="stable", domain_violation_ratio=0.0, clipped_output_ratio=0.0, sample_count=30
    )

    moved = DetectionResult(found=True, face_box=(330, 81, 160, 160))  # centre x ~0.64
    for _ in range(5):
        pipeline._update_head_drift(moved, frame)

    assert pipeline._cursor_skip_reason(1.0, True, stable) == "head moved since calibration"
    assert pipeline._smoothing_target_visible(1.0, True, stable) is False

    home = DetectionResult(found=True, face_box=(240, 81, 160, 160))  # centre x 0.5
    for _ in range(5):
        pipeline._update_head_drift(home, frame)

    assert pipeline._cursor_skip_reason(1.0, True, stable) == "none"
    assert pipeline._smoothing_target_visible(1.0, True, stable) is True


def test_drift_hint_tells_user_which_way_to_move() -> None:
    from visimove.calibration.head_drift import HeadDriftState, drift_hint

    config = HeadDriftConfig()
    assert drift_hint(HeadDriftState("drifted", center_shift=0.02, scale_ratio=1.18), config) == "lean back"
    assert drift_hint(HeadDriftState("drifted", center_shift=0.02, scale_ratio=0.79), config) == "move closer"
    assert drift_hint(HeadDriftState("drifted", center_shift=0.12, scale_ratio=1.0), config) == (
        "return to your calibration position"
    )
    assert drift_hint(HeadDriftState("drifted", center_shift=0.12, scale_ratio=1.2), config) == (
        "lean back, return to your calibration position"
    )


def test_preview_status_reports_held_cursor_with_hint() -> None:
    from dataclasses import replace

    from visimove.calibration.head_drift import HeadDriftState

    pipeline = _pipeline_with_monitor()
    result = object.__new__(__import__("visimove.pipeline.realtime_pipeline", fromlist=["FrameResult"]).FrameResult)
    held = {"cursor_skip_reason": "head moved since calibration",
            "head_drift": HeadDriftState("drifted", center_shift=0.01, scale_ratio=1.2)}
    for key, value in held.items():
        object.__setattr__(result, key, value)
    assert pipeline._cursor_state_text(result)[0] == "Cursor HELD: lean back"

    object.__setattr__(result, "cursor_skip_reason", "cursor paused")
    assert pipeline._cursor_state_text(result)[0].startswith("Cursor: PAUSED")
    object.__setattr__(result, "cursor_skip_reason", "none")
    assert pipeline._cursor_state_text(result)[0] == "Cursor: ACTIVE"


def test_face_touching_frame_edge_is_detected() -> None:
    from visimove.calibration.head_drift import face_touches_frame_edge

    assert face_touches_frame_edge((200, 100, 160, 200), 640, 360) is False
    assert face_touches_frame_edge((200, 180, 160, 180), 640, 360) is True  # chin cut off at the bottom
    assert face_touches_frame_edge((0, 100, 160, 200), 640, 360) is True
    assert face_touches_frame_edge(None, 640, 360) is False


def test_drift_hint_gives_direction_in_users_terms() -> None:
    from visimove.calibration.head_drift import HeadDriftState, drift_hint

    config = HeadDriftConfig()
    # Face drifted to the image's right = the user moved to their left.
    assert drift_hint(HeadDriftState("drifted", 0.12, 1.0, center_dx=0.12, center_dy=0.0), config) == "move right"
    assert drift_hint(HeadDriftState("drifted", 0.12, 1.0, center_dx=-0.12, center_dy=0.0), config) == "move left"
    assert drift_hint(HeadDriftState("drifted", 0.11, 1.2, center_dx=0.0, center_dy=0.11), config) == "lean back, move up"


def test_warn_only_drift_never_holds_cursor() -> None:
    pipeline = _pipeline_with_monitor()
    pipeline.head_drift_monitor = HeadDriftMonitor(BASELINE, HeadDriftConfig(window_size=5, min_samples=3, hold_cursor=False))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    stable = LiveTrackingQualityState(quality="stable", domain_violation_ratio=0.0, clipped_output_ratio=0.0, sample_count=30)
    for _ in range(5):
        pipeline._update_head_drift(DetectionResult(found=True, face_box=(330, 81, 160, 160)), frame)

    assert pipeline._head_drift_state().blocks_cursor is True  # drift is still detected for the warning
    assert pipeline._cursor_skip_reason(1.0, True, stable) == "none"
    assert pipeline._smoothing_target_visible(1.0, True, stable) is True
