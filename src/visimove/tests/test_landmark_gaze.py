import random

import numpy as np

from visimove.calibration.calibration_points import generate_calibration_points
from visimove.calibration.calibration_store import CalibrationSample
from visimove.calibration.calibration_ui import CalibrationUi, CalibrationUiConfig
from visimove.calibration.holdout import generate_holdout_points
from visimove.gaze.landmark_gaze import (
    PREPROCESSING_VERSION,
    LandmarkGazeAdapter,
    LandmarkRidgeModel,
    landmark_model_path,
)
from visimove.pipeline.realtime_pipeline import build_gaze_backend_config
from visimove.types import DetectionResult

WIDTH, HEIGHT = 2560, 1440


def _features_for(x: float, y: float, rng: random.Random, dims: int = 20) -> list[float]:
    """Synthetic feature vector: two informative dimensions plus noise dimensions."""
    return [x / WIDTH + rng.gauss(0, 0.002), y / HEIGHT + rng.gauss(0, 0.002)] + [rng.gauss(0, 1) for _ in range(dims - 2)]


def test_ridge_model_learns_linear_relation_and_round_trips(tmp_path) -> None:
    rng = random.Random(1)
    targets = [(rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)) for _ in range(300)]
    features = [_features_for(x, y, rng) for x, y in targets]

    model = LandmarkRidgeModel.fit(features, targets, alpha=1.0, screen_width=WIDTH, screen_height=HEIGHT)
    prediction = model.predict([_features_for(1280, 720, rng)])[0]
    assert abs(prediction[0] - 1280) < 60 and abs(prediction[1] - 720) < 60

    path = tmp_path / "m.landmark_model.json"
    model.save(path)
    loaded = LandmarkRidgeModel.load(path)
    assert np.allclose(loaded.predict(features[:5]), model.predict(features[:5]))
    assert loaded.to_dict()["preprocessing_version"] == PREPROCESSING_VERSION


def test_adapter_without_landmarks_reports_zero_confidence() -> None:
    result = LandmarkGazeAdapter().estimate(None, DetectionResult(found=False))
    assert result.confidence == 0.0


def test_model_path_is_derived_from_profile_path() -> None:
    assert landmark_model_path("data/calibration/user_profile_landmark.json").name == (
        "user_profile_landmark.landmark_model.json"
    )
    config = {"gaze": {"gaze_backend": "landmark"}, "calibration": {"profile_path": "data/calibration/p.json"}}
    assert build_gaze_backend_config(config)["model_path"].endswith("p.landmark_model.json")


def test_calibration_fits_landmark_model_and_keeps_check_points_held_out() -> None:
    rng = random.Random(4)
    ui = object.__new__(CalibrationUi)
    ui.config = CalibrationUiConfig(gaze_backend="landmark", holdout_enabled=True, landmark_ridge_alpha=1.0)
    ui.screen_width, ui.screen_height = WIDTH, HEIGHT
    training = generate_calibration_points("9", WIDTH, HEIGHT)
    holdout = generate_holdout_points(WIDTH, HEIGHT, len(training))
    ui.points, ui.training_point_count = training + holdout, len(training)
    ui.samples, ui.sample_diagnostics, ui.holdout_samples = [], [], []
    t = 0.0
    for point in training + holdout:
        for _ in range(20):
            t += 0.01
            ui.samples.append(CalibrationSample((0.5, 0.5), (point.screen_x, point.screen_y), t, 0.75))
            ui.sample_diagnostics.append({"t": t, "eyetrax": _features_for(point.screen_x, point.screen_y, rng)})

    ui._split_holdout_samples()
    model = ui._fit_landmark_model()

    assert model is not None
    # Raw gaze now holds normalized predictions, so check points land near their targets.
    for sample in ui.holdout_samples:
        assert abs(sample.raw_gaze[0] * (WIDTH - 1) - sample.target_screen[0]) < 250
        assert abs(sample.raw_gaze[1] * (HEIGHT - 1) - sample.target_screen[1]) < 250
    raw, targets = ui._mapping_training_data()
    assert len(raw) == 9


def _adapter_with_base(rng: random.Random) -> LandmarkGazeAdapter:
    grid = [(x, y) for x in (300, 1280, 2260) for y in (170, 720, 1270)]
    feats, targets = [], []
    for x, y in grid:
        for _ in range(30):
            feats.append(_features_for(x, y, rng))
            targets.append((float(x), float(y)))
    model = LandmarkRidgeModel.fit(feats, targets, alpha=1.0, screen_width=WIDTH, screen_height=HEIGHT)
    return LandmarkGazeAdapter(model=model, base_features=feats, base_targets=targets, max_confirmed=20)


def test_confirmed_selections_correct_drift() -> None:
    rng = random.Random(9)
    adapter = _adapter_with_base(rng)
    # Drift: looking at (1800, 1000) now produces the features of (1600, 900).
    drifted = [_features_for(1600, 900, rng) for _ in range(20)]
    before = adapter.model.predict(drifted).mean(axis=0)

    for _ in range(5):
        assert adapter.add_confirmed(drifted, (1800.0, 1000.0)) is True
    after = adapter.model.predict(drifted).mean(axis=0)

    assert np.hypot(*(after - (1800, 1000))) < np.hypot(*(before - (1800, 1000)))


def test_adaptation_needs_model_and_calibration_frames() -> None:
    assert LandmarkGazeAdapter().add_confirmed([[0.1] * 20], (1.0, 1.0)) is False
    assert LandmarkGazeAdapter(model=_adapter_with_base(random.Random(2)).model).add_confirmed([[0.1] * 20], (1.0, 1.0)) is False


def test_snapped_dwell_teaches_gaze_model_only_when_enabled() -> None:
    from visimove.cursor.base_cursor_controller import DryRunCursorController
    from visimove.cursor.cursor_safety import CursorSafety
    from visimove.cursor.dwell import DwellSelector
    from visimove.pipeline.realtime_pipeline import RealtimePipelineConfig, RealtimeVisiMovePipeline
    from visimove.types import ScreenPoint
    from visimove.utils.screen import ScreenBounds

    class Recorder:
        def __init__(self):
            self.calls = []

        def add_confirmed(self, frames, target):
            self.calls.append((len(frames), target))
            return True

    def make(adaptive: bool) -> RealtimeVisiMovePipeline:
        pipeline = object.__new__(RealtimeVisiMovePipeline)
        pipeline.config = RealtimePipelineConfig(snap_radius_px=200, adaptive_recalibration=adaptive)
        pipeline.cursor = DryRunCursorController(safety=CursorSafety(bounds=ScreenBounds(2560, 1440), paused=False))
        pipeline.snap_element_at = lambda x, y: ("ButtonControl", (1100, 600, 1200, 640)) if 1100 <= x <= 1200 and 600 <= y <= 640 else None
        pipeline.gaze_model = Recorder()
        pipeline.dwell_selector = DwellSelector(dwell_time_ms=1000, radius_px=120, anchor="centroid")
        pipeline._recent_features = __import__("collections").deque([(9.0, [0.0]), (9.5, [0.1]), (10.0, [0.2])])
        return pipeline

    enabled = make(True)
    enabled._dwell_click(ScreenPoint(1060, 620), now=10.0)
    assert enabled.gaze_model.calls == [(3, (1150.0, 620.0))]

    disabled = make(False)
    disabled._dwell_click(ScreenPoint(1060, 620), now=10.0)
    assert disabled.gaze_model.calls == []


def test_pursuit_path_covers_screen_inside_margin_and_quality_accepts_unique_targets() -> None:
    from visimove.calibration.calibration_quality import analyze_calibration_quality

    ui = object.__new__(CalibrationUi)
    ui.config = CalibrationUiConfig(pursuit_seconds=26, pursuit_margin=0.05)
    ui.screen_width, ui.screen_height = WIDTH, HEIGHT
    path = [ui._pursuit_position(t / 10) for t in range(260)]
    xs, ys = [p[0] for p in path], [p[1] for p in path]

    assert path[0] == (WIDTH // 2, HEIGHT // 2)
    assert min(xs) >= 0.05 * WIDTH - 2 and max(xs) <= 0.95 * WIDTH + 2
    assert max(xs) - min(xs) > 0.85 * WIDTH and max(ys) - min(ys) > 0.85 * HEIGHT
    assert len(set(path)) > 250  # hundreds of distinct targets, not 9

    rng = random.Random(5)
    samples = [
        CalibrationSample((0.2 + 0.6 * x / WIDTH + rng.gauss(0, 0.01), 0.2 + 0.6 * y / HEIGHT), (x, y), i * 0.03, 0.75)
        for i, (x, y) in enumerate(path)
    ]
    report = analyze_calibration_quality(samples, expected_point_count=0, mapping_model_training_success=True,
                                         min_samples_per_point=1, in_sample_error_checks=False)
    assert report.quality == "good", report.warnings


def test_history_appends_sessions_and_keeps_newest(tmp_path) -> None:
    from visimove.gaze.landmark_gaze import append_history, landmark_history_path, load_history

    path = landmark_history_path(tmp_path / "user_profile_landmark.json")
    assert path.name == "user_profile_landmark.history.npz"
    assert load_history(path)[0].shape[0] == 0

    for session in range(7):
        kept = append_history(path, [[float(session)] * 4] * 3, [(session, session)] * 3, max_sessions=5)
    x, y = load_history(path)
    assert kept == 5
    assert x.shape == (15, 4)
    assert sorted({int(v) for v in x[:, 0]}) == [2, 3, 4, 5, 6]

    # A different feature layout starts a fresh history instead of crashing.
    assert append_history(path, [[1.0] * 6], [(1, 1)], max_sessions=5) == 1
