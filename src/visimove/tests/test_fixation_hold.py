from visimove.smoothing.fixation_hold import FixationHoldFilter
from visimove.pipeline.realtime_pipeline import build_smoothing_filter


class PassThrough:
    def __init__(self) -> None:
        self.last = None

    def update(self, x, y, timestamp):
        if x is None or y is None:
            return self.last
        self.last = (float(x), float(y))
        return self.last


def test_wander_inside_radius_keeps_cursor_still() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=3)
    outputs = [hold.update(500 + dx, 500 + dy, i * 0.1) for i, (dx, dy) in enumerate(
        [(0, 0), (60, 0), (-70, 20), (40, -80), (-30, 50)]
    )]
    assert set(outputs) == {(500.0, 500.0)}
    assert hold.debug_state().endswith("hold_fixation")


def test_deliberate_move_releases_after_confirm_frames() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=3)
    hold.update(500, 500, 0.0)
    assert hold.update(900, 500, 0.1) == (500.0, 500.0)
    assert hold.update(900, 500, 0.2) == (500.0, 500.0)
    assert hold.update(900, 500, 0.3) == (900.0, 500.0)
    assert hold.update(920, 510, 0.4) == (900.0, 500.0)


def test_single_outlier_does_not_move_cursor() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=3)
    hold.update(500, 500, 0.0)
    hold.update(1500, 900, 0.1)
    assert hold.update(510, 505, 0.2) == (500.0, 500.0)
    assert hold.update(1500, 900, 0.3) == (500.0, 500.0)


def test_missing_gaze_holds_and_resets_confirmation() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=2)
    hold.update(500, 500, 0.0)
    hold.update(900, 500, 0.1)
    assert hold.update(None, None, 0.2) == (500.0, 500.0)
    assert hold.update(900, 500, 0.3) == (500.0, 500.0)
    assert hold.update(900, 500, 0.4) == (900.0, 500.0)


def test_set_position_and_reset_reanchor() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=3)
    hold.set_position((200, 300))
    assert hold.update(250, 300, 0.0) == (200.0, 300.0)
    hold.reset()
    assert hold.update(700, 700, 0.1) == (700.0, 700.0)


def test_builder_wraps_configured_filter_only_when_enabled() -> None:
    config = {"filter": "one_euro", "screen_width": 2560, "screen_height": 1440}
    assert not isinstance(build_smoothing_filter(config), FixationHoldFilter)
    wrapped = build_smoothing_filter({**config, "fixation_hold_enabled": True, "fixation_hold_radius_px": 90})
    assert isinstance(wrapped, FixationHoldFilter)
    assert wrapped.radius_px == 90
    assert wrapped.debug_state().startswith("one_euro")


def test_glide_slides_to_released_position_instead_of_jumping() -> None:
    hold = FixationHoldFilter(PassThrough(), radius_px=100, confirm_frames=1, glide=0.5)
    hold.update(500, 500, 0.0)
    assert hold.update(900, 500, 0.1) == (700.0, 500.0)
    assert hold.update(900, 500, 0.2) == (800.0, 500.0)
    assert hold.update(910, 500, 0.3) == (850.0, 500.0)
