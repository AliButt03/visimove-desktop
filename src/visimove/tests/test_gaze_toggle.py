from visimove.cursor.gaze_toggle import GazeToggle, top_centre_rect
from visimove.types import ScreenPoint


def test_toggle_fires_once_after_hold_then_needs_gaze_to_leave() -> None:
    toggle = GazeToggle(top_centre_rect(2560), hold_seconds=2.0, margin_px=80)
    on, off = ScreenPoint(1280, 40), ScreenPoint(1280, 700)
    fired = [toggle.update(on, i * 0.1) for i in range(40)]
    assert fired.count(True) == 1 and fired.index(True) == 20
    assert toggle.update(off, 4.1) is False
    assert [toggle.update(on, 4.2 + i * 0.1) for i in range(21)].count(True) == 1


def test_glance_and_lost_face_reset_progress() -> None:
    toggle = GazeToggle(top_centre_rect(2560), hold_seconds=2.0)
    for i in range(15):
        toggle.update(ScreenPoint(1280, 40), i * 0.1)
    assert 0.6 < toggle.progress < 0.8
    assert toggle.update(None, 1.6) is False and toggle.progress == 0.0
    assert toggle.contains(ScreenPoint(1280 - 220 - 70, 140))  # inside the gaze margin
    assert not toggle.contains(ScreenPoint(1280, 300))
