from __future__ import annotations

from types import SimpleNamespace

from visimove.blink import BlinkResult, BlinkStateMachine, BlinkStateMachineConfig, ClickEvent
from visimove.blink.ear_blink_model import (
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
    EarBlinkModel,
    EarBlinkModelConfig,
    eye_aspect_ratio,
)
from visimove.detection.base_detector import DetectorResult
from visimove.pipeline.realtime_pipeline import (
    RealtimePipelineConfig,
    RealtimeVisiMovePipeline,
    build_blink_model,
)


def _eye_points(points: list[tuple[float, float]], indices: tuple[int, ...], cx: float, ear: float) -> None:
    width = 40.0
    half_open = ear * width / 2.0
    p1, p2, p3, p4, p5, p6 = indices
    points[p1] = (cx - width / 2, 100.0)
    points[p4] = (cx + width / 2, 100.0)
    points[p2] = (cx - 7, 100.0 - half_open)
    points[p3] = (cx + 7, 100.0 - half_open)
    points[p6] = (cx - 7, 100.0 + half_open)
    points[p5] = (cx + 7, 100.0 + half_open)


def _detection(left_ear: float, right_ear: float | None = None) -> DetectorResult:
    points: list[tuple[float, float]] = [(0.0, 0.0)] * 478
    _eye_points(points, LEFT_EYE_EAR_INDICES, 200.0, left_ear)
    _eye_points(points, RIGHT_EYE_EAR_INDICES, 300.0, left_ear if right_ear is None else right_ear)
    return DetectorResult(found=True, face_box=(150, 50, 200, 200), landmarks={"points": points})


def _warmed_model(open_ear: float = 0.30) -> EarBlinkModel:
    model = EarBlinkModel(EarBlinkModelConfig(warmup_frames=5))
    for _ in range(5):
        model.infer(None, _detection(open_ear))
    return model


def test_eye_aspect_ratio_matches_geometry() -> None:
    points: list[tuple[float, float]] = [(0.0, 0.0)] * 478
    _eye_points(points, LEFT_EYE_EAR_INDICES, 200.0, 0.3)
    assert abs(eye_aspect_ratio(points, LEFT_EYE_EAR_INDICES) - 0.3) < 1e-9


def test_open_eyes_are_not_closed_and_closed_eyes_are() -> None:
    model = _warmed_model(0.30)
    assert abs(model.baseline - 0.30) < 1e-6
    assert model.infer(None, _detection(0.30)).combined_closed_probability == 0.0
    assert model.infer(None, _detection(0.08)).combined_closed_probability == 1.0


def test_default_threshold_works_before_warmup() -> None:
    model = EarBlinkModel()
    assert model.infer(None, _detection(0.32)).combined_closed_probability == 0.0
    assert model.infer(None, _detection(0.05)).combined_closed_probability == 1.0


def test_one_eye_closed_does_not_count_as_blink_with_min_combine() -> None:
    model = _warmed_model(0.30)
    result = model.infer(None, _detection(0.30, right_ear=0.05))
    assert result.right_closed_probability == 1.0
    assert result.combined_closed_probability == 0.0


def test_baseline_adapts_to_small_eyes() -> None:
    model = _warmed_model(0.20)
    assert model.infer(None, _detection(0.20)).combined_closed_probability == 0.0
    assert model.infer(None, _detection(0.10)).combined_closed_probability == 1.0


def test_blinks_do_not_lower_baseline() -> None:
    model = _warmed_model(0.30)
    for _ in range(50):
        model.infer(None, _detection(0.05))
    assert abs(model.baseline - 0.30) < 1e-6


def test_missing_landmarks_return_empty_result() -> None:
    model = EarBlinkModel()
    result = model.infer(None, DetectorResult(found=True, face_box=(0, 0, 10, 10)))
    assert result.combined_closed_probability == 0.0
    assert model.infer(None, DetectorResult(found=False)).confidence == 0.0


def test_ear_backend_builds_from_config() -> None:
    model = build_blink_model({"backend": "ear", "ear_threshold": 0.18, "ear_combine": "mean"})
    assert isinstance(model, EarBlinkModel)
    assert model.config.ear_threshold == 0.18
    assert model.config.combine == "mean"


def test_deliberate_blink_clicks_and_natural_blink_does_not() -> None:
    machine = BlinkStateMachine(BlinkStateMachineConfig(min_blink_ms=350, max_blink_ms=900, long_blink_ms=1300))
    model = _warmed_model(0.30)

    def run(closed_ms: int, start: float) -> list[ClickEvent]:
        events = []
        t = start
        for _ in range(closed_ms // 33):
            prob = model.infer(None, _detection(0.06)).combined_closed_probability
            events.append(machine.update(prob, t))
            t += 0.033
        for _ in range(30):
            prob = model.infer(None, _detection(0.30)).combined_closed_probability
            events.append(machine.update(prob, t))
            t += 0.033
        return [event for event in events if event is not None]

    assert run(200, 0.0) == []
    assert run(500, 10.0) == [ClickEvent.LEFT_CLICK]
    assert not machine.busy


def _hold_target(threshold: float = 0.35, release_ms: int = 150) -> SimpleNamespace:
    return SimpleNamespace(
        config=RealtimePipelineConfig(blink_freeze_threshold=threshold, blink_freeze_release_ms=release_ms),
        blink_state_machine=BlinkStateMachine(),
        _blink_hold_until=0.0,
    )


def _blink(probability: float) -> BlinkResult:
    return BlinkResult(probability, probability, probability, 1.0)


def test_cursor_freezes_while_eyes_close_and_releases_after_delay() -> None:
    target = _hold_target()
    hold = RealtimeVisiMovePipeline._update_blink_hold
    assert hold(target, _blink(0.0), 1.0) is False
    assert hold(target, _blink(0.5), 1.1) is True
    assert hold(target, _blink(0.0), 1.2) is True
    assert hold(target, _blink(0.0), 1.3) is False


def test_cursor_freeze_can_be_disabled() -> None:
    target = _hold_target()
    target.config = RealtimePipelineConfig(blink_freeze_enabled=False)
    assert RealtimeVisiMovePipeline._update_blink_hold(target, _blink(1.0), 1.0) is False
