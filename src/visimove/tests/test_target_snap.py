from visimove.cursor.base_cursor_controller import DryRunCursorController
from visimove.cursor.cursor_safety import CursorSafety
from visimove.cursor.target_snap import snap_point
from visimove.pipeline.realtime_pipeline import RealtimePipelineConfig, RealtimeVisiMovePipeline
from visimove.types import ScreenPoint
from visimove.utils.screen import ScreenBounds


def _screen(*elements):
    """Fake UI Automation: elements are (type, (l, t, r, b)); a pane covers everything else."""
    def element_at(x, y):
        for kind, (l, t, r, b) in elements:
            if l <= x <= r and t <= y <= b:
                return kind, (l, t, r, b)
        return "PaneControl", (0, 0, 2560, 1440)
    return element_at


def test_snaps_to_nearby_button_centre() -> None:
    element_at = _screen(("ButtonControl", (1100, 600, 1200, 640)))
    assert snap_point(1000, 620, 200, element_at) == (1150, 620)


def test_prefers_element_under_gaze_and_ignores_far_or_non_clickable() -> None:
    element_at = _screen(
        ("ButtonControl", (980, 600, 1040, 640)),
        ("ButtonControl", (1150, 600, 1190, 640)),
        ("TextControl", (900, 400, 1100, 450)),
    )
    assert snap_point(1000, 620, 200, element_at) == (1010, 620)
    assert snap_point(500, 1000, 150, element_at) == (500, 1000)


def test_dwell_click_warps_to_snapped_target_then_clicks() -> None:
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig(snap_radius_px=200)
    pipeline.cursor = DryRunCursorController(safety=CursorSafety(bounds=ScreenBounds(2560, 1440), paused=False))
    pipeline.snap_element_at = _screen(("ListItemControl", (1100, 600, 1300, 640)))

    pipeline._dwell_click(ScreenPoint(1050, 620))

    assert pipeline.cursor.last_position == (1200, 620)
    assert pipeline.cursor.left_click_count == 1
