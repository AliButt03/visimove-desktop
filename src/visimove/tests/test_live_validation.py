from visimove.calibration.live_validation import (
    ValidationSample,
    ValidationTarget,
    simulate_dwell,
    summarize_run,
    summarize_target,
    validation_targets,
)


def _sample(t: float, x: int, y: int, *, safety_ok: bool = True, blink_hold: bool = False) -> ValidationSample:
    return ValidationSample(
        timestamp=t,
        smoothed_x=x,
        smoothed_y=y,
        raw_x=0.5,
        raw_y=0.6,
        face_found=True,
        safety_ok=safety_ok,
        blink_hold=blink_hold,
        domain_outside=not safety_ok,
    )


def test_validation_targets_are_held_out_and_reach_edges() -> None:
    targets = validation_targets(2560, 1440)

    assert len(targets) == 12
    xs = {target.x for target in targets}
    ys = {target.y for target in targets}
    # Calibration targets sit at 12%/50%/88%; every validation column is off-grid, so no
    # validation target coincides with a calibration point.
    assert not xs & {307, 1280, 2252}
    assert min(xs) < 200 and max(xs) > 2360
    assert min(ys) < 150 and max(ys) > 1290


def test_summarize_target_reports_error_and_jitter_from_usable_samples_only() -> None:
    target = ValidationTarget("center", 1000, 500)
    samples = [_sample(i * 0.05, 1100, 500 + (i % 2) * 10) for i in range(20)]
    samples.append(_sample(1.0, 2500, 1400, safety_ok=False))
    samples.append(_sample(1.05, 2500, 1400, blink_hold=True))

    report = summarize_target(target, samples, dwell_time_ms=500, dwell_radius_px=35, hit_radius_px=150)

    assert report.frames == 22
    assert report.usable_frames == 20
    assert report.error_x_px == 100
    assert abs(report.error_y_px - 5) <= 5
    assert report.hit is True
    assert report.jitter_rms_px is not None and report.jitter_rms_px <= 10
    assert report.safety_block_ratio == 1 / 22
    assert report.blink_hold_ratio == 1 / 22


def test_target_without_usable_samples_is_not_a_hit() -> None:
    target = ValidationTarget("corner", 100, 100)
    samples = [_sample(i * 0.05, 100, 100, safety_ok=False) for i in range(10)]

    report = summarize_target(target, samples, dwell_time_ms=500, dwell_radius_px=35, hit_radius_px=150)

    assert report.error_px is None
    assert report.hit is False
    assert report.dwell_fired is False


def test_dwell_simulation_resets_on_unusable_frames() -> None:
    steady = [_sample(i * 0.1, 500, 500) for i in range(6)]
    interrupted = steady[:4] + [_sample(0.4, 500, 500, blink_hold=True)] + [
        _sample(0.5 + i * 0.1, 500, 500) for i in range(4)
    ]

    fired, elapsed_ms, point = simulate_dwell(steady, dwell_time_ms=500, dwell_radius_px=35)
    assert fired is True
    assert elapsed_ms == 500
    assert point is not None and (point.x, point.y) == (500, 500)

    fired, _elapsed, _point = simulate_dwell(interrupted, dwell_time_ms=500, dwell_radius_px=35)
    assert fired is False


def test_summarize_run_aggregates_hits_reach_and_fps() -> None:
    left = summarize_target(
        ValidationTarget("left", 100, 700),
        [_sample(i * 0.05, 150, 700) for i in range(30)],
        dwell_time_ms=500,
        dwell_radius_px=35,
        hit_radius_px=150,
    )
    right = summarize_target(
        ValidationTarget("right", 2400, 700),
        [_sample(i * 0.05, 2000, 700) for i in range(30)],
        dwell_time_ms=500,
        dwell_radius_px=35,
        hit_radius_px=150,
    )

    summary = summarize_run([left, right], 2560, 1440, elapsed_seconds=4.0, processed_frames=60, hit_radius_px=150)

    assert summary["targets_hit"] == 1
    assert summary["dwell_fired"] == 2
    assert summary["dwell_on_target"] == 1
    assert summary["mean_error_px"] == (50 + 400) / 2
    assert summary["reach_x_fraction"] == (2000 - 150) / 2560
    assert summary["processing_fps"] == 15.0
