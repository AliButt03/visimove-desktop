from visimove.cursor.base_cursor_controller import DryRunCursorController
from visimove.cursor.cursor_safety import CursorSafety
from visimove.cursor.dwell import DwellSelector
from visimove.cursor.zoom_click import ZoomClick
from visimove.pipeline.realtime_pipeline import RealtimePipelineConfig, RealtimeVisiMovePipeline
from visimove.types import ScreenPoint
from visimove.utils.screen import ScreenBounds


def _zoom() -> ZoomClick:
    return ZoomClick(2560, 1440, zoom=4.0, timeout_seconds=8.0)


def test_region_is_centred_and_clamped_so_taskbar_is_reachable() -> None:
    zoom = _zoom()
    assert zoom.region_for(1280, 720) == (960, 540, 640, 360)
    assert zoom.region_for(1280, 1420) == (960, 1080, 640, 360)  # bottom edge: taskbar inside region
    assert zoom.region_for(5, 5) == (0, 0, 640, 360)


def test_selection_maps_zoomed_gaze_back_with_a_quarter_of_the_error() -> None:
    zoom = _zoom()
    calls = []
    zoom.open(1280, 1420, now=0.0, grab=lambda bbox: calls.append(bbox) or "img", show=lambda *a: calls.append("show"))
    assert calls == [(960, 1080, 1600, 1440), "show"]
    # 200 px gaze error in the zoom view is 50 px on the real screen.
    action, (target, kind) = zoom.select(1280 + 200, 1300, close=lambda: calls.append("close"))
    assert action == "click" and kind == "left"
    assert target == (960 + 370, 1080 + 325)
    assert zoom.active is False and calls[-1] == "close"


def test_zoom_expires_without_click() -> None:
    zoom = _zoom()
    zoom.open(100, 100, now=10.0, grab=lambda b: None, show=lambda *a: None)
    assert not zoom.expired(17.9)
    assert zoom.expired(18.0)


def test_pipeline_first_dwell_opens_zoom_second_clicks_real_target() -> None:
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig()
    pipeline.cursor = DryRunCursorController(safety=CursorSafety(bounds=ScreenBounds(2560, 1440), paused=False))
    pipeline.dwell_selector = DwellSelector(dwell_time_ms=1000, radius_px=120, anchor="centroid")
    zoom = _zoom()
    pipeline.zoom_click = zoom
    zoom.open = lambda x, y, now: ZoomClick.open(zoom, x, y, now, grab=lambda b: None, show=lambda *a: None)
    zoom.cancel = lambda close=None: ZoomClick.cancel(zoom, close=lambda: None)

    assert pipeline._dwell_selected(ScreenPoint(1280, 720), now=1.0) == "zoom_open"
    assert pipeline.cursor.left_click_count == 0
    assert pipeline._dwell_selected(ScreenPoint(1280, 720), now=3.0) == "zoom_left_click"
    assert pipeline.cursor.last_position == (1280, 720)
    assert pipeline.cursor.left_click_count == 1
    assert zoom.active is False


def test_blink_mode_clicks_only_inside_zoom_after_long_closure() -> None:
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig(blink_click_enabled=True, blink_click_ms=1500)
    pipeline.cursor = DryRunCursorController(safety=CursorSafety(bounds=ScreenBounds(2560, 1440), paused=False))
    pipeline.dwell_selector = None
    zoom = _zoom()
    pipeline.zoom_click = zoom
    zoom.open = lambda x, y, now: ZoomClick.open(zoom, x, y, now, grab=lambda b: None, show=lambda *a: None)
    zoom.cancel = lambda close=None: ZoomClick.cancel(zoom, close=lambda: None)
    point = ScreenPoint(1280, 720)

    assert pipeline._blink_click(1600, point, 1.0) == "none"  # no zoom open: blinks never click
    zoom.open(1280, 720, 1.0)
    assert pipeline._blink_click(900, point, 2.0) == "none"  # ordinary blink inside zoom
    assert pipeline.cursor.left_click_count == 0
    assert pipeline._blink_click(1600, point, 3.0) == "blink_zoom_left_click"
    assert pipeline.cursor.left_click_count == 1


def test_blink_mode_off_by_default() -> None:
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig()
    zoom = _zoom()
    zoom.region = zoom.region_for(1280, 720)
    pipeline.zoom_click = zoom
    assert pipeline._blink_click(5000, ScreenPoint(1280, 720), 1.0) == "none"


def test_region_snaps_to_nearby_edge_so_taskbar_and_corners_are_visible() -> None:
    zoom = ZoomClick(2560, 1440, zoom=3.0)  # region 853x480
    left, top, width, height = zoom.region_for(1280, 1150)  # gaze stuck ~290 px above the bottom
    assert top + height == 1440 and top <= 1150
    assert zoom.region_for(200, 200)[:2] == (0, 0)  # near a corner: corner included
    assert zoom.region_for(1280, 720)[:2] == (1280 - 426, 720 - 240)  # centre: unchanged


def test_display_margin_maps_bordered_view_back_to_region() -> None:
    zoom = ZoomClick(2560, 1440, zoom=3.0, display_margin=0.12)
    zoom.region = zoom.region_for(1280, 1300)  # bottom edge snapped: rows 960-1439
    mx, my = round(2560 * 0.12), round(1440 * 0.12)
    assert zoom.to_screen(1280, 1440 - my - 1)[1] >= 1438  # bottom of the drawn view = real bottom row
    assert zoom.to_screen(1280, 1440 - 1)[1] == 1439  # border clamps to the edge
    assert zoom.to_screen(mx, my) == zoom.region[:2]


def test_second_level_zooms_inside_first_then_clicks_with_chosen_type() -> None:
    import numpy as np

    shown = []
    zoom = ZoomClick(2560, 1440, zoom=3.0, display_margin=0.12, levels=2, click_buttons=True)
    zoom.open(1280, 720, 0.0, grab=lambda b: np.zeros((b[3] - b[1], b[2] - b[0], 3), np.uint8),
              show=lambda image, *rest: shown.append(image.shape))
    first = zoom.region
    bx, by, bw, bh = zoom.buttons()["double"]
    assert zoom.select(bx + bw // 2, by + bh // 2, 1.0) == ("type", "double")
    assert zoom.select(1280, 720, 2.0) == ("zoom", None)
    left, top, width, height = zoom.region
    assert (width, height) == (284, 160)
    assert first[0] <= left and left + width <= first[0] + first[2]
    assert first[1] <= top and top + height <= first[1] + first[3]
    assert shown[-1] == (160, 284, 3)  # cropped from the first screenshot, no re-grab
    action, (target, kind) = zoom.select(1280, 720, 3.0, close=lambda: None)
    assert action == "click" and kind == "double"
    assert abs(target[0] - 1280) <= 2 and abs(target[1] - 720) <= 2
    assert zoom.click_type == "left" and not zoom.active
