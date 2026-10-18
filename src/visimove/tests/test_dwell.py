from visimove.cursor.dwell import DwellSelector
from visimove.types import ScreenPoint


def test_dwell_fires_once_until_cursor_leaves_anchor() -> None:
    dwell = DwellSelector(dwell_time_ms=900, radius_px=35)
    point = ScreenPoint(100, 100)

    assert dwell.update(point, timestamp=1.0) is False
    assert dwell.update(point, timestamp=1.8) is False
    assert dwell.update(point, timestamp=1.9) is True
    assert dwell.update(point, timestamp=3.0) is False

    assert dwell.update(ScreenPoint(200, 100), timestamp=3.1) is False
    assert dwell.update(ScreenPoint(200, 100), timestamp=4.0) is True


def test_dwell_reset_requires_a_new_full_fixation() -> None:
    dwell = DwellSelector(dwell_time_ms=900, radius_px=35)
    point = ScreenPoint(100, 100)

    dwell.update(point, timestamp=1.0)
    dwell.reset()

    assert dwell.update(point, timestamp=2.0) is False
    assert dwell.update(point, timestamp=2.8) is False
    assert dwell.update(point, timestamp=2.9) is True


def test_centroid_dwell_tolerates_wander_that_resets_first_point_anchor() -> None:
    # Gaze wanders between x=500 and x=590: each swing is 90 px from the last first-point anchor,
    # so an 80 px first-point dwell keeps restarting, while every point is within 45 px of x=545.
    path = [ScreenPoint(500 + dx, 500) for dx in (0, 45, 90, 45) * 4]
    first = DwellSelector(dwell_time_ms=1000, radius_px=80, anchor="first")
    centroid = DwellSelector(dwell_time_ms=1000, radius_px=80, anchor="centroid")

    first_fired = [first.update(p, timestamp=i * 0.1) for i, p in enumerate(path)]
    centroid_fired = [centroid.update(p, timestamp=i * 0.1) for i, p in enumerate(path)]

    assert not any(first_fired)
    assert centroid_fired.count(True) == 1
    assert centroid_fired.index(True) == 10


def test_centroid_dwell_fires_once_until_gaze_leaves() -> None:
    dwell = DwellSelector(dwell_time_ms=500, radius_px=50, anchor="centroid")
    fired = [dwell.update(ScreenPoint(300, 300), timestamp=i * 0.1) for i in range(20)]
    assert fired.count(True) == 1

    assert dwell.update(ScreenPoint(900, 300), timestamp=2.1) is False
    later = [dwell.update(ScreenPoint(900, 300), timestamp=2.2 + i * 0.1) for i in range(6)]
    assert later.count(True) == 1


def test_centroid_dwell_does_not_fire_across_a_large_move_or_after_reset() -> None:
    dwell = DwellSelector(dwell_time_ms=500, radius_px=50, anchor="centroid")
    points = [ScreenPoint(300, 300)] * 3 + [ScreenPoint(700, 300)] * 3
    assert not any(dwell.update(p, timestamp=i * 0.1) for i, p in enumerate(points))

    dwell.reset()
    assert dwell.update(ScreenPoint(700, 300), timestamp=0.7) is False


def test_unknown_dwell_anchor_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        DwellSelector(anchor="middle")


def test_centroid_dwell_radius_override_accepts_wider_wander() -> None:
    points = [ScreenPoint(1000 + (150 if i % 2 else -150), 500) for i in range(14)]
    narrow = DwellSelector(dwell_time_ms=1200, radius_px=120, anchor="centroid")
    wide = DwellSelector(dwell_time_ms=1200, radius_px=120, anchor="centroid")
    assert not any(narrow.update(p, timestamp=i * 0.1) for i, p in enumerate(points))
    assert any(wide.update(p, timestamp=i * 0.1, radius_px=180) for i, p in enumerate(points))


def test_centroid_dwell_needs_gaze_to_leave_before_firing_again() -> None:
    dwell = DwellSelector(dwell_time_ms=1200, radius_px=120, anchor="centroid")
    fired = [dwell.update(ScreenPoint(700, 300), timestamp=i * 0.1) for i in range(40)]
    assert fired.count(True) == 1  # staring on does not fire a second (zoom) click
    moved = [dwell.update(ScreenPoint(1300, 700), timestamp=4.0 + i * 0.1) for i in range(14)]
    assert moved.count(True) == 1
