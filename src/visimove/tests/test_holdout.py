import random

from visimove.calibration.calibration_points import generate_calibration_points
from visimove.calibration.calibration_quality import analyze_calibration_quality
from visimove.calibration.calibration_store import CalibrationSample
from visimove.calibration.calibration_ui import CalibrationUi, CalibrationUiConfig
from visimove.calibration.holdout import (
    generate_holdout_points,
    holdout_quality,
    select_mapping_by_holdout,
    worse_quality,
)

WIDTH, HEIGHT = 2560, 1440


def _raw_for(x: float, y: float, bias: float = 0.0, coupling: float = 0.0) -> tuple[float, float]:
    """Linear screen-to-raw relation; ``coupling`` makes raw Y depend on X, as measured live."""
    return 0.35 + 0.30 * x / WIDTH + bias, 0.45 + 0.35 * y / HEIGHT - coupling * x / WIDTH - bias


def _samples(points, count: int = 20, biases=None, coupling: float = 0.0) -> list[CalibrationSample]:
    rng = random.Random(7)
    samples = []
    for index, point in enumerate(points):
        bias = 0.0 if biases is None else biases[index]
        raw_x, raw_y = _raw_for(point.screen_x, point.screen_y, bias, coupling)
        for _ in range(count):
            samples.append(
                CalibrationSample(
                    raw_gaze=(raw_x + rng.uniform(-0.002, 0.002), raw_y + rng.uniform(-0.002, 0.002)),
                    target_screen=(point.screen_x, point.screen_y),
                    timestamp=0.0,
                    confidence=0.75,
                )
            )
    return samples


def _training_means(points, biases, coupling: float = 0.0):
    raw = [_raw_for(p.screen_x, p.screen_y, b, coupling) for p, b in zip(points, biases)]
    targets = [(float(p.screen_x), float(p.screen_y)) for p in points]
    return raw, targets


def test_holdout_points_sit_between_calibration_targets() -> None:
    training = generate_calibration_points("9", WIDTH, HEIGHT)
    holdout = generate_holdout_points(WIDTH, HEIGHT, first_index=len(training))

    assert len(holdout) == 4
    assert [p.index for p in holdout] == [9, 10, 11, 12]
    training_targets = {(p.screen_x, p.screen_y) for p in training}
    assert not training_targets & {(p.screen_x, p.screen_y) for p in holdout}


def test_holdout_selection_prefers_affine_when_raw_y_depends_on_x() -> None:
    training = generate_calibration_points("9", WIDTH, HEIGHT)
    # Live sessions showed the right column reading lower raw Y; separable grid cannot model it.
    raw, targets = _training_means(training, [0.0] * 9, coupling=0.06)
    holdout_samples = _samples(generate_holdout_points(WIDTH, HEIGHT, 9), coupling=0.06)

    selection = select_mapping_by_holdout(
        raw, targets, holdout_samples, candidates=("grid", "affine"), min_samples_per_point=15, min_points=3
    )

    assert selection is not None
    model, evaluation, errors = selection
    assert evaluation.model_type == "affine"
    assert errors["affine"] < errors["grid"]
    assert len(evaluation.points) == 4


def test_holdout_selection_returns_none_without_enough_check_points() -> None:
    training = generate_calibration_points("9", WIDTH, HEIGHT)
    raw, targets = _training_means(training, [0.0] * 9)
    holdout_samples = _samples(generate_holdout_points(WIDTH, HEIGHT, 9)[:2])

    assert (
        select_mapping_by_holdout(
            raw, targets, holdout_samples, candidates=("grid", "affine"), min_samples_per_point=15, min_points=3
        )
        is None
    )


def test_holdout_quality_thresholds_and_ordering() -> None:
    assert holdout_quality(150, good_px=200, acceptable_px=300) == "good"
    assert holdout_quality(250, good_px=200, acceptable_px=300) == "acceptable"
    assert holdout_quality(320, good_px=200, acceptable_px=300) == "poor"
    assert worse_quality("good", "acceptable") == "acceptable"
    assert worse_quality("poor", "good") == "poor"
    assert worse_quality("needs_review", "acceptable") == "needs_review"


def test_quality_can_ignore_in_sample_fit_errors_but_keeps_sanity_checks() -> None:
    samples = _samples(generate_calibration_points("9", WIDTH, HEIGHT))
    diagnostics = {
        "mapping_warnings": ["worst calibration point X error is high (500.0px)"],
        "mapping_mean_absolute_error_x": 900.0,
        "mapping_target_x_range": 1945.0,
        "mapped_x_range": 1900.0,
        "mapped_y_range": 1000.0,
    }

    in_sample = analyze_calibration_quality(samples, 9, True, mapping_diagnostics=diagnostics)
    held_out = analyze_calibration_quality(
        samples, 9, True, mapping_diagnostics=diagnostics, in_sample_error_checks=False
    )
    stuck = analyze_calibration_quality(
        samples, 9, True, mapping_diagnostics={**diagnostics, "mapped_y_stuck_at_zero": True},
        in_sample_error_checks=False,
    )

    assert in_sample.quality == "poor"
    assert held_out.quality == "good"
    assert stuck.quality == "poor"


def _ui_with_samples(biases, holdout_points_used: int = 4) -> CalibrationUi:
    ui = object.__new__(CalibrationUi)
    ui.config = CalibrationUiConfig(mapping_model_type="auto", holdout_enabled=True)
    ui.screen_width, ui.screen_height = WIDTH, HEIGHT
    training = generate_calibration_points("9", WIDTH, HEIGHT)
    holdout = generate_holdout_points(WIDTH, HEIGHT, len(training))
    ui.points = training + holdout
    ui.training_point_count = len(training)
    ui.samples = _samples(training, biases=biases) + _samples(holdout[:holdout_points_used])
    ui.holdout_samples = []
    return ui


def test_calibration_ui_keeps_check_points_out_of_training_and_rates_by_holdout() -> None:
    ui = _ui_with_samples([0.0] * 9)
    ui._split_holdout_samples()

    assert len(ui.points) == 9
    assert len(ui.holdout_samples) == 4 * 20
    assert {s.target_screen for s in ui.samples} == {(p.screen_x, p.screen_y) for p in ui.points}

    raw, targets = ui._mapping_training_data()
    fitted, holdout = ui._fit_mapping_with_holdout(raw, targets)
    assert fitted.model_type in {"grid", "affine"}
    assert holdout is not None

    base = analyze_calibration_quality(ui.samples, 9, True, in_sample_error_checks=False)
    rated = ui._apply_holdout_quality(base, holdout)
    assert rated.quality == "good"
    assert rated.metrics["holdout"]["mean_error_px"] < 50


def test_calibration_ui_marks_unverified_accuracy_as_needs_review() -> None:
    ui = _ui_with_samples([0.0] * 9, holdout_points_used=2)
    ui._split_holdout_samples()
    raw, targets = ui._mapping_training_data()

    fitted, holdout = ui._fit_mapping_with_holdout(raw, targets)
    rated = ui._apply_holdout_quality(analyze_calibration_quality(ui.samples, 9, True), holdout)

    assert holdout is None
    assert fitted.model_type == "grid"
    assert rated.quality == "needs_review"
    assert any("check points" in warning for warning in rated.warnings)


def test_unusable_calibration_never_replaces_active_profile(tmp_path, monkeypatch) -> None:
    import visimove.calibration.calibration_ui as calibration_ui

    saved: list[str] = []
    monkeypatch.setattr(calibration_ui, "save_calibration_profile", lambda _profile, path: saved.append(str(path)))
    active = tmp_path / "user_profile_mobilegaze.json"
    active.write_text("{}", encoding="utf-8")
    ui = object.__new__(CalibrationUi)
    ui.config = CalibrationUiConfig(output_path=str(active), protect_active_profile=True)

    path, message = ui._save_profile(object(), "poor")
    assert path == tmp_path / "user_profile_mobilegaze.rejected.json"
    assert "previous profile kept" in message
    path, _ = ui._save_profile(object(), "needs_review")
    assert path.name.endswith(".rejected.json")

    for usable in ("good", "acceptable"):
        path, _ = ui._save_profile(object(), usable)
        assert path == active
    assert saved == [str(tmp_path / "user_profile_mobilegaze.rejected.json")] * 2 + [str(active)] * 2
