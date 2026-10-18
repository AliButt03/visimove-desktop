from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
from time import monotonic
from typing import Any

import cv2

from visimove.blink import BlinkModel, BlinkResult, BlinkStateMachine, BlinkStateMachineConfig, ClickEvent
from visimove.blink import EarBlinkModel, EarBlinkModelConfig
from visimove.blink import KeyboardDummyBlinkModel, OcecBlinkAdapter, OnnxBlinkModel, OnnxBlinkModelConfig
from visimove.calibration import AxisAdjustmentConfig, AxisAdjustmentResult, apply_axis_adjustment
from visimove.calibration import CalibrationMapper, LiveTrackingQualityMonitor, LiveTrackingQualityState
from visimove.calibration import MappingDebugInfo, load_calibration_profile
from visimove.calibration.head_drift import HeadDriftMonitor, HeadDriftState, build_head_drift_config
from visimove.calibration.head_drift import drift_hint, face_baseline_from_metrics, face_pose_from_box
from visimove.calibration.head_drift import face_touches_frame_edge
from visimove.camera.base import CameraConfig
from visimove.camera.webcam import WebcamCamera
from visimove.cursor import CursorController, CursorSafety, CursorSafetyConfig, DwellSelector, VelocityCursorFilter
from visimove.cursor import DryRunCursorController, PyAutoGuiCursorController, Win32CursorController
from visimove.detection import BaseDetector, DummyDetector, MediaPipeFaceMeshDetector, OpenCvHaarDetector
from visimove.detection import YoloDetector
from visimove.gaze import BaseGazeModel, EyeTraxAdapter, GazeBackendUnavailable
from visimove.gaze import GazeFollowerAdapter, GazeResult, MobileGazeAdapter, MovingDummyGazeModel
from visimove.gaze.landmark_gaze import LandmarkGazeAdapter, landmark_model_path
from visimove.pipeline.performance_monitor import PipelinePerformanceMonitor
from visimove.smoothing.fixation_hold import FixationHoldFilter
from visimove.cursor.target_snap import ElementAt, snap_point, uia_element_at
from visimove.ui.pause_button import build_pause_button
from visimove.cursor.gaze_toggle import GazeToggle, top_centre_rect
from visimove.cursor.zoom_click import ZoomClick
from visimove.smoothing import AdaptiveSmoothingFilter, DeadzoneFilter, EmaFilter, FixationFilter, KalmanFilter2D, OneEuroFilter2D
from visimove.types import DetectionResult, ScreenPoint
from visimove.utils.screen import get_screen_bounds


@dataclass(frozen=True)
class RealtimePipelineConfig:
    show_preview: bool = True
    dry_run: bool = True
    report_interval_seconds: float = 1.0
    show_debug: bool = False
    debug_interval_seconds: float = 0.5
    blink_click_enabled: bool = False
    control_file: str | None = None
    blink_click_ms: float = 1500.0
    # Stop cleanly after this many seconds (releases the camera); None runs until 'q'.
    duration_seconds: float | None = None
    snap_radius_px: int = 200
    adaptive_recalibration: bool = False
    cursor_enabled: bool = False
    calibration_quality: str = "unknown"
    calibration_warnings: tuple[str, ...] = ()
    allow_unstable_live_gaze: bool = False
    block_cursor_when_outside_calibration_domain: bool = True
    live_domain_violation_ratio_threshold: float = 0.30
    live_domain_window_size: int = 30
    axis_adjustment: AxisAdjustmentConfig = field(default_factory=AxisAdjustmentConfig)
    cursor_control_mode: str = "absolute"
    blink_freeze_enabled: bool = True
    blink_freeze_threshold: float = 0.35
    blink_freeze_release_ms: int = 150


@dataclass(frozen=True)
class FrameResult:
    detection: DetectionResult
    gaze: GazeResult
    blink: BlinkResult
    mapped: ScreenPoint
    mapping_debug: MappingDebugInfo
    live_quality: LiveTrackingQualityState
    axis_adjustment: AxisAdjustmentResult
    smoothed: ScreenPoint
    blink_hold: bool
    # True when face, confidence and live-domain gates would allow movement (ignores pause/enable).
    safety_target_visible: bool
    cursor_skip_reason: str
    click_name: str
    head_drift: HeadDriftState = HeadDriftState("disabled")


class RealtimeVisiMovePipeline:
    def __init__(
        self,
        camera: WebcamCamera,
        detector: BaseDetector,
        gaze_model: BaseGazeModel,
        blink_model: BlinkModel,
        blink_state_machine: BlinkStateMachine,
        mapper: CalibrationMapper,
        smoother: Any,
        cursor: CursorController,
        performance: PipelinePerformanceMonitor,
        config: RealtimePipelineConfig,
        dwell_selector: DwellSelector | None = None,
        head_drift_monitor: HeadDriftMonitor | None = None,
        snap_element_at: ElementAt | None = None,
        zoom_click: ZoomClick | None = None,
        pause_toggle: GazeToggle | None = None,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.gaze_model = gaze_model
        self.blink_model = blink_model
        self.blink_state_machine = blink_state_machine
        self.mapper = mapper
        self.smoother = smoother
        self.cursor = cursor
        self.performance = performance
        self.config = config
        self.dwell_selector = dwell_selector
        self.head_drift_monitor = head_drift_monitor
        self.snap_element_at = snap_element_at
        self.zoom_click = zoom_click
        self.pause_toggle = pause_toggle
        self._recent_features: deque[tuple[float, list[float]]] = deque(maxlen=120)
        self._head_drift = HeadDriftState("disabled")
        self._last_debug_at = 0.0
        self._blink_hold_until = 0.0
        self.live_quality_monitor = LiveTrackingQualityMonitor(
            window_size=config.live_domain_window_size,
            unsafe_ratio_threshold=config.live_domain_violation_ratio_threshold,
        )

    def run(self) -> None:
        self.camera.open()
        started_at = monotonic()
        toggle = getattr(self, "pause_toggle", None)
        pause_button = build_pause_button(toggle.rect) if toggle is not None else None
        try:
            while True:
                now = monotonic()
                if self.config.duration_seconds is not None and now - started_at >= self.config.duration_seconds:
                    print(f"Tracking stopped after {self.config.duration_seconds:g} s.")
                    break
                with self.performance.stage("camera"):
                    webcam_frame = self.camera.read()
                if webcam_frame is None:
                    raise RuntimeError("Webcam returned no frame. Try another camera index.")

                frame = webcam_frame.frame
                result = self.process_frame(frame, now)
                if pause_button is not None and toggle is not None:
                    safety = getattr(self.cursor, "safety", None)
                    zoom = getattr(self, "zoom_click", None)
                    pause_button.render(
                        bool(getattr(safety, "paused", False)), toggle.progress, visible=not (zoom is not None and zoom.active)
                    )

                self.performance.mark_frame()
                if self.config.show_debug and now - self._last_debug_at >= self.config.debug_interval_seconds:
                    self._last_debug_at = now
                    self._print_debug(
                        detection=result.detection,
                        gaze=result.gaze,
                        blink=result.blink,
                        mapped=result.mapped,
                        axis_adjustment=result.axis_adjustment,
                        mapping_debug=result.mapping_debug,
                        live_quality=result.live_quality,
                        smoothed=result.smoothed,
                        click_name=result.click_name,
                        cursor_skip_reason=result.cursor_skip_reason,
                    )
                command = self._take_control_command(now)
                if command == "pause_toggle":
                    self._toggle_cursor_pause()
                elif command == "stop":
                    print("Tracking stopped from the control window.")
                    break
                if self.config.show_preview:
                    self._draw_preview(frame, result)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("b") and hasattr(self.blink_model, "trigger"):
                        self.blink_model.trigger()
                    if key == ord("p"):
                        self._toggle_cursor_pause()
                    if key == ord("c"):
                        self._recenter_velocity_control()
                    if key == ord("q"):
                        break

                if self.performance.should_report(self.config.report_interval_seconds):
                    print(self.performance.format_report())
        finally:
            self.camera.close()
            if pause_button is not None:
                pause_button.close()
            if self.config.show_preview:
                cv2.destroyAllWindows()

    def process_frame(self, frame: Any, now: float) -> FrameResult:
        """Run every stage from detection to cursor/click for one camera frame."""
        with self.performance.stage("detector"):
            detection = self.detector.detect(frame, now)
            self._update_head_drift(detection, frame)
        with self.performance.stage("gaze"):
            gaze = self.gaze_model.estimate(frame, detection)
            features = gaze.metadata.get("eyetrax_features") if self.config.adaptive_recalibration else None
            if features is not None:
                self._recent_features.append((now, features))
        with self.performance.stage("blink"):
            blink = self.blink_model.infer(frame, detection)
            self.blink_state_machine.update(  # drives blink freeze (busy) and last_blink_ms
                blink.combined_closed_probability,
                now,
            )
        with self.performance.stage("calibration"):
            screen_point, mapping_debug = self.mapper.map_with_debug(gaze)
            live_quality = self.live_quality_monitor.update(mapping_debug)
            axis_adjustment = apply_axis_adjustment(
                screen_point,
                self.mapper.screen_width,
                self.mapper.screen_height,
                self.config.axis_adjustment,
            )
        with self.performance.stage("smoothing"):
            adjusted_point = axis_adjustment.after
            control_point = (
                _velocity_control_point(gaze, self.mapper.screen_width, self.mapper.screen_height)
                if self.config.cursor_control_mode == "velocity"
                else adjusted_point
            )
            target_visible = detection.found and detection.eyes is not None
            blink_hold = self._update_blink_hold(blink, now)
            safety_target_visible = self._smoothing_target_visible(
                gaze.confidence,
                target_visible,
                live_quality,
            )
            smoothing_target_visible = safety_target_visible and not blink_hold
            if smoothing_target_visible:
                smoothed_xy = self.smoother.update(control_point.x, control_point.y, now)
            else:
                smoothed_xy = self.smoother.update(None, None, now)
            if smoothed_xy is None:
                smoothed = control_point
            else:
                smoothed = ScreenPoint(round(smoothed_xy[0]), round(smoothed_xy[1]))
        with self.performance.stage("cursor"):
            skip_reason = self._cursor_skip_reason(gaze.confidence, target_visible, live_quality)
            cursor_target_visible = target_visible and skip_reason == "none"
            self.cursor.move_to(
                smoothed.x,
                smoothed.y,
                gaze_confidence=gaze.confidence,
                target_visible=cursor_target_visible,
            )
            zoom = getattr(self, "zoom_click", None)
            blink_ms = getattr(self.blink_state_machine, "last_blink_ms", None)
            if blink_ms is not None:
                self.blink_state_machine.last_blink_ms = None
                if self.config.show_debug:
                    print(f"Blink: {blink_ms:.0f} ms t={now:.1f}")
            # Closed eyes give out-of-domain gaze, so the domain gate is still closed when they open;
            # the click point is the cursor frozen before the blink, so that gate does not apply.
            blink_click_allowed = target_visible and skip_reason in {"none", "live gaze outside calibrated domain"}
            click_name = self._blink_click(blink_ms, smoothed, now) if blink_click_allowed else "none"
            if (
                self.config.blink_click_enabled
                and blink_ms is not None
                and blink_ms >= self.config.blink_click_ms
                and click_name == "none"
            ):
                why = "zoom view not open" if not (zoom is not None and zoom.active) else f"cursor blocked: {skip_reason}"
                print(f"Long blink {blink_ms:.0f} ms did not click ({why}).")
            dwell_allowed = cursor_target_visible and self._dwell_allowed() and not blink_hold
            toggle = getattr(self, "pause_toggle", None)
            if toggle is not None:
                # Gaze is still tracked while paused, so the same button resumes; ignored under a zoom view.
                gaze_point = smoothed if target_visible and skip_reason in {"none", "cursor paused"} else None
                if zoom is not None and zoom.active:
                    gaze_point = None
                if toggle.update(gaze_point, now):
                    self._toggle_cursor_pause()
                    click_name = "pause_toggle"
                if gaze_point is not None and toggle.contains(gaze_point):
                    dwell_allowed = False  # looking at the button must never click what is under it
            if zoom is not None and zoom.expired(now):
                zoom.cancel()
                print("Zoom closed without a selection.")
            # In blink mode the click inside the zoom view is a blink, so dwell only opens the zoom.
            if self.config.blink_click_enabled and zoom is not None and zoom.active:
                dwell_allowed = False
            if dwell_allowed and click_name == "none" and self.dwell_selector is not None:
                radius = zoom.dwell_radius_px if zoom is not None and zoom.active else None
                if self.dwell_selector.update(smoothed, timestamp=now, radius_px=radius):
                    click_name = f"dwell_{self._dwell_selected(smoothed, now)}"
            elif self.dwell_selector is not None:
                self.dwell_selector.reset()
            if click_name != "none":
                print(f"Click: {click_name} at ({smoothed.x},{smoothed.y}) t={now:.1f}")

        return FrameResult(
            detection=detection,
            gaze=gaze,
            blink=blink,
            mapped=screen_point,
            mapping_debug=mapping_debug,
            live_quality=live_quality,
            axis_adjustment=axis_adjustment,
            smoothed=smoothed,
            blink_hold=blink_hold,
            safety_target_visible=safety_target_visible,
            cursor_skip_reason=skip_reason,
            click_name=click_name,
            head_drift=self._head_drift_state(),
        )

    def _blink_click(self, blink_ms: float | None, point: ScreenPoint, now: float) -> str:
        """Blink mode (opt-in): eyes closed for ``blink_click_ms`` clicks inside an open zoom view only.

        Shorter blinks never click: a 2026-10-18 test gave 4 unintended clicks in 60 s at 350 ms.
        ``point`` is the cursor frozen just before the eyes closed.
        """
        zoom = getattr(self, "zoom_click", None)
        if not self.config.blink_click_enabled or zoom is None or not zoom.active:
            return "none"
        if blink_ms is None or blink_ms < self.config.blink_click_ms:
            return "none"
        return f"blink_{self._dwell_selected(point, now)}"

    def _dwell_selected(self, point: ScreenPoint, now: float) -> str:
        """First dwell opens the magnified view (when enabled); a dwell inside it clicks the real target."""
        zoom = getattr(self, "zoom_click", None)
        if zoom is None:
            self._dwell_click(point, now)
            return "dwell_left_click"
        if not zoom.active:
            # No dwell reset: the selector stays quiet until gaze leaves the fired point, so the
            # zoom click needs a new fixation (6 clicks fired on the unmoved gaze, 2026-10-18).
            zoom.open(point.x, point.y, now)
            return "zoom_open"
        action, value = zoom.select(point.x, point.y, now)
        if action == "type":
            return f"zoom_type_{value}"
        if action == "zoom":
            return "zoom_in"
        (x, y), kind = value
        self.cursor.warp_to(x, y)
        {"left": self.cursor.left_click, "double": self.cursor.double_click, "right": self.cursor.right_click}[kind]()
        return f"zoom_{kind}_click"

    def _dwell_click(self, point: ScreenPoint, now: float = 0.0) -> None:
        element_at = getattr(self, "snap_element_at", None)
        if element_at is not None:
            x, y = snap_point(point.x, point.y, self.config.snap_radius_px, element_at)
            # shortcut: "snapped" means the point moved; a gaze exactly on an element centre is not learned.
            if (x, y) != (point.x, point.y):
                self.cursor.warp_to(x, y)
                self._learn_selection((x, y), now)
        self.cursor.left_click()

    def _learn_selection(self, target: tuple[int, int], now: float) -> None:
        """A dwell that snapped onto a real UI element labels the recent gaze frames with its centre."""
        if not self.config.adaptive_recalibration:
            return
        add_confirmed = getattr(self.gaze_model, "add_confirmed", None)
        if not callable(add_confirmed):
            return
        window = (self.dwell_selector.dwell_time_ms if self.dwell_selector else 1200) / 1000.0
        frames = [features for t, features in self._recent_features if now - t <= window]
        if add_confirmed(frames, (float(target[0]), float(target[1]))):
            print(f"Gaze model adapted from a confirmed selection at {target} ({len(frames)} frames).")
        self._recent_features.clear()

    def _update_head_drift(self, detection: DetectionResult, frame: Any) -> None:
        monitor = self.head_drift_monitor
        if monitor is None:
            return
        height, width = frame.shape[:2]
        pose = face_pose_from_box(detection.face_box, width, height) if detection.found else None
        previous = self._head_drift_state().status
        self._head_drift = monitor.update(pose)
        if self._head_drift.status != previous and self._head_drift.status in {"drifted", "ok"}:
            print(self._position_text(self._head_drift))

    def _position_text(self, state: HeadDriftState) -> str | None:
        """Where the user sits compared with calibration; accuracy is best at 'good'."""
        monitor = self.head_drift_monitor
        if monitor is None or state.status not in {"drifted", "ok"}:
            return None
        if state.status == "ok":
            return "Position: good"
        return f"Position: {drift_hint(state, monitor.config)}"

    def _head_drift_state(self) -> HeadDriftState:
        return getattr(self, "_head_drift", HeadDriftState("disabled"))

    def _head_drift_blocks(self) -> bool:
        monitor = getattr(self, "head_drift_monitor", None)
        hold = monitor.config.hold_cursor if monitor is not None else True
        return hold and self._head_drift_state().blocks_cursor

    def _draw_preview(self, frame: Any, result: FrameResult) -> None:
        detection, gaze, blink, point = result.detection, result.gaze, result.blink, result.smoothed
        if detection.face_box:
            x, y, w, h = detection.face_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 180, 70), 2)
        if detection.eyes:
            for eye in (detection.eyes.left, detection.eyes.right):
                if eye:
                    x, y, w, h = eye
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (230, 180, 40), 2)
        # Mirror like a selfie camera so moving left moves the face left in the preview; text after.
        frame = cv2.flip(frame, 1)

        status = (
            f"gaze_conf={gaze.confidence:.2f} gaze=({gaze.point.x:.2f},{gaze.point.y:.2f}) "
            f"screen=({point.x},{point.y}) blink={blink.combined_closed_probability:.2f}"
        )
        cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, "q: quit | b: fake blink (dummy) | p: pause/resume", (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        state_text, state_color = self._cursor_state_text(result)
        cv2.putText(frame, state_text, (12, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
        position = self._position_text(result.head_drift)
        if position is not None:
            good = position == "Position: good"
            cv2.putText(frame, position, (12, frame.shape[0] - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (80, 220, 80) if good else (0, 200, 255), 2)
        if face_touches_frame_edge(detection.face_box, frame.shape[1], frame.shape[0]):
            cv2.putText(frame, "Face partly outside camera view: tilt camera or adjust seat",
                        (12, frame.shape[0] - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("VisiMove Tracking", frame)

    def _cursor_state_text(self, result: FrameResult) -> tuple[str, tuple[int, int, int]]:
        reason = result.cursor_skip_reason
        if reason == "none":
            return "Cursor: ACTIVE", (80, 220, 80)
        if reason == "cursor paused":
            return "Cursor: PAUSED (press p)", (0, 200, 255)
        if reason == "cursor disabled":
            return "Cursor: preview only", (200, 200, 200)
        if reason == "head moved since calibration" and self.head_drift_monitor is not None:
            hint = drift_hint(result.head_drift, self.head_drift_monitor.config)
            return f"Cursor HELD: {hint}", (0, 0, 255)
        return f"Cursor HELD: {reason}", (0, 0, 255)

    def _take_control_command(self, now: float) -> str | None:
        """Read and delete the one-word command the control window writes (pause_toggle | stop)."""
        path = self.config.control_file
        if not path or now - getattr(self, "_last_control_at", 0.0) < 0.3:
            return None
        self._last_control_at = now
        try:
            command = Path(path).read_text(encoding="utf-8").strip()
            Path(path).unlink()
        except OSError:
            return None
        return command

    def _toggle_cursor_pause(self) -> None:
        safety = getattr(self.cursor, "safety", None)
        if safety is not None and getattr(safety, "paused", True):
            self.cursor.resume()
            set_position = getattr(self.smoother, "set_position", None)
            if callable(set_position):
                set_position(getattr(safety, "current_position", None))
            begin_neutral_calibration = getattr(self.smoother, "begin_neutral_calibration", None)
            if callable(begin_neutral_calibration):
                begin_neutral_calibration()
                print("Look at the screen center for one second to set neutral gaze.")
            if self.dwell_selector is not None:
                self.dwell_selector.reset()
            print("Cursor resumed.")
        else:
            self.cursor.pause()
            print("Cursor paused.")

    def _recenter_velocity_control(self) -> None:
        begin_neutral_calibration = getattr(self.smoother, "begin_neutral_calibration", None)
        if not callable(begin_neutral_calibration):
            return
        begin_neutral_calibration()
        if self.dwell_selector is not None:
            self.dwell_selector.reset()
        print("Velocity control recentering: look at the screen center for one second.")

    def _update_blink_hold(self, blink: BlinkResult, now: float) -> bool:
        """Freeze the cursor while the eyes close so a blink click lands where the user was looking.

        Gaze estimates jump when eyelids close, so new gaze targets are ignored from the start of
        eye closure until the blink click is resolved, plus a short release delay.
        """
        if not self.config.blink_freeze_enabled:
            return False
        closing = blink.combined_closed_probability >= self.config.blink_freeze_threshold
        if closing or getattr(self.blink_state_machine, "busy", False):
            self._blink_hold_until = now + self.config.blink_freeze_release_ms / 1000.0
            return True
        return now < self._blink_hold_until

    def _dwell_allowed(self) -> bool:
        if self.config.cursor_control_mode != "velocity":
            return True
        return _format_smoothing_state(self.smoother) == "velocity_hold"
    def _cursor_skip_reason(
        self,
        gaze_confidence: float,
        target_visible: bool,
        live_quality: LiveTrackingQualityState,
    ) -> str:
        if self.config.dry_run or not self.config.cursor_enabled:
            return "cursor disabled"
        safety = getattr(self.cursor, "safety", None)
        if safety is not None and getattr(safety, "paused", False):
            return "cursor paused"
        if not target_visible:
            return "no face/eyes"
        min_confidence = getattr(getattr(safety, "config", None), "min_gaze_confidence", 0.0)
        if gaze_confidence < min_confidence:
            return "low gaze confidence"
        if (
            self.config.block_cursor_when_outside_calibration_domain
            and not self.config.allow_unstable_live_gaze
            and live_quality.quality == "unsafe"
        ):
            return "live gaze outside calibrated domain"
        if self._head_drift_blocks():
            return "head moved since calibration"
        return "none"

    def _smoothing_target_visible(
        self,
        gaze_confidence: float,
        target_visible: bool,
        live_quality: LiveTrackingQualityState,
    ) -> bool:
        if not target_visible:
            return False
        safety = getattr(self.cursor, "safety", None)
        if (
            self.config.cursor_control_mode == "velocity"
            and self.config.cursor_enabled
            and safety is not None
            and getattr(safety, "paused", False)
        ):
            return False
        min_confidence = getattr(getattr(safety, "config", None), "min_gaze_confidence", 0.0)
        if gaze_confidence < min_confidence:
            return False
        if (
            self.config.block_cursor_when_outside_calibration_domain
            and not self.config.allow_unstable_live_gaze
            and live_quality.quality == "unsafe"
        ):
            return False
        if self._head_drift_blocks():
            return False
        return True

    def _print_debug(
        self,
        detection: DetectionResult,
        gaze: GazeResult,
        blink: BlinkResult,
        mapped: ScreenPoint,
        axis_adjustment: AxisAdjustmentResult,
        mapping_debug: MappingDebugInfo,
        live_quality: LiveTrackingQualityState,
        smoothed: ScreenPoint,
        click_name: str,
        cursor_skip_reason: str,
    ) -> None:
        gaze_backend = str(gaze.metadata.get("backend", "unknown"))
        gaze_reason = str(gaze.metadata.get("unavailable_reason", "none"))
        fallback = "yes" if gaze.metadata.get("fallback", False) else "no"
        print(
            "DEBUG "
            f"gaze_backend={gaze_backend} "
            f"fallback={fallback} "
            f"raw_gaze=({gaze.point.x:.3f},{gaze.point.y:.3f}) "
            f"{_format_gaze_filter_debug(gaze.metadata)}"
            f"{_format_gaze_native_debug(gaze.metadata)}"
            f"calibration_raw_domain={_format_domain(mapping_debug)} "
            f"raw_domain_status={mapping_debug.raw_domain_status} "
            f"raw_domain_violation={_format_violations(mapping_debug.raw_domain_violations)} "
            f"mapped_input_after_domain_clamp=({mapping_debug.mapped_input_x:.3f},{mapping_debug.mapped_input_y:.3f}) "
            f"mapped_raw_before_screen_clamp=({mapping_debug.before_clamp_x:.1f},{mapping_debug.before_clamp_y:.1f}) "
            f"mapped_after_clamp=({mapped.x},{mapped.y}) "
            f"edge_reach_after=({axis_adjustment.after_edge_reach.x},{axis_adjustment.after_edge_reach.y}) "
            f"edge_reach_enabled={'yes' if axis_adjustment.edge_reach_enabled else 'no'} "
            f"edge_margin_px={axis_adjustment.edge_margin_px} "
            f"edge_boost={'yes' if axis_adjustment.edge_boost_enabled else 'no'} "
            f"edge_boost_gamma={axis_adjustment.edge_boost_gamma:.2f} "
            f"adjusted_after_gain=({axis_adjustment.after.x},{axis_adjustment.after.y}) "
            f"smoothed=({smoothed.x},{smoothed.y}) "
            f"smoothing_state={_format_smoothing_state(self.smoother)} "
            f"cursor_mode={self.config.cursor_control_mode} "
            f"horizontal_gain={axis_adjustment.horizontal_gain:.2f} "
            f"vertical_gain={axis_adjustment.vertical_gain:.2f} "
            f"horizontal_offset={axis_adjustment.horizontal_offset:.1f} "
            f"vertical_offset={axis_adjustment.vertical_offset:.1f} "
            f"live_tracking_quality={live_quality.quality} "
            f"live_domain_violation_ratio={live_quality.domain_violation_ratio:.2f} "
            f"gaze_conf={gaze.confidence:.2f} "
            f"gaze_reason={gaze_reason} "
            f"blink={blink.combined_closed_probability:.2f} "
            f"click={click_name} "
            f"cursor_enabled={'yes' if self.config.cursor_enabled else 'no'} "
            f"cursor_skip={cursor_skip_reason} "
            f"face_found={'yes' if detection.found else 'no'} "
            f"head_drift={self._head_drift_state().status} "
            f"head_shift={_fmt_optional(self._head_drift_state().center_shift)} "
            f"head_scale={_fmt_optional(self._head_drift_state().scale_ratio)} "
            f"calibration_quality={self.config.calibration_quality}"
        )
        if self.config.calibration_warnings:
            print("DEBUG calibration_warnings=" + " | ".join(self.config.calibration_warnings[:3]))


def _velocity_control_point(gaze: GazeResult, screen_width: int, screen_height: int) -> ScreenPoint:
    """Scale continuous normalized gaze into direction space for relative control."""
    raw_x = min(max(float(gaze.raw_x), 0.0), 1.0)
    raw_y = min(max(float(gaze.raw_y), 0.0), 1.0)
    return ScreenPoint(
        round(raw_x * max(screen_width - 1, 0)),
        round(raw_y * max(screen_height - 1, 0)),
    )

def build_realtime_pipeline(config: dict[str, Any]) -> RealtimeVisiMovePipeline:
    camera_config = CameraConfig(**config.get("camera", {}))
    performance_config = config.get("performance", {})
    pipeline_config = config.get("pipeline", {})
    cursor_config = config.get("cursor", {})
    blink_config = config.get("blink", {})
    detection_config = config.get("detection", {})
    gaze_config = config.get("gaze", {})
    smoothing_config = dict(config.get("smoothing", {}))
    calibration_config = config.get("calibration", {})

    dry_run = bool(pipeline_config.get("dry_run", True)) or not bool(cursor_config.get("enabled", False))
    screen_bounds = get_screen_bounds()
    smoothing_config.setdefault("screen_width", screen_bounds.width)
    smoothing_config.setdefault("screen_height", screen_bounds.height)

    safety = CursorSafety(
        bounds=screen_bounds,
        config=CursorSafetyConfig(
            min_gaze_confidence=float(cursor_config.get("min_gaze_confidence", 0.65)),
            max_speed_px_per_sec=float(cursor_config.get("max_speed_px_per_sec", 1400)),
            click_cooldown_ms=int(cursor_config.get("click_cooldown_ms", 500)),
            movement_duration_sec=float(cursor_config.get("movement_duration_sec", 0.03)),
            emergency_pause_key=str(cursor_config.get("emergency_pause_key", "p")),
        ),
        paused=bool(cursor_config.get("start_paused", True)),
    )

    backend = str(cursor_config.get("backend", "pyautogui")).lower()
    cursor: CursorController
    if dry_run:
        cursor = DryRunCursorController(safety=safety)
    elif backend == "win32":
        cursor = Win32CursorController(safety=safety)
    else:
        cursor = PyAutoGuiCursorController(
            safety=safety,
            movement_duration_sec=float(cursor_config.get("movement_duration_sec", 0.03)),
        )

    cursor_control_mode = str(cursor_config.get("control_mode", "absolute")).lower()
    if cursor_control_mode == "velocity":
        smoother = VelocityCursorFilter(
            screen_width=screen_bounds.width,
            screen_height=screen_bounds.height,
            initial_position=safety.current_position,
            deadzone=float(cursor_config.get("velocity_deadzone", 0.20)),
            horizontal_deadzone=float(cursor_config.get("velocity_horizontal_deadzone", 0.10)),
            vertical_deadzone=float(cursor_config.get("velocity_vertical_deadzone", 0.06)),
            max_speed_px_per_sec=float(cursor_config.get("velocity_max_speed_px_per_sec", 1400)),
            response_exponent=float(cursor_config.get("velocity_response_exponent", 1.35)),
            max_dt_seconds=float(cursor_config.get("velocity_max_dt_seconds", 0.10)),
            edge_margin_px=int(cursor_config.get("velocity_edge_margin_px", 8)),
            neutral_acquisition_seconds=float(cursor_config.get("velocity_neutral_acquisition_seconds", 1.0)),
            neutral_min_samples=int(cursor_config.get("velocity_neutral_min_samples", 8)),
            median_window=int(cursor_config.get("velocity_median_window", 5)),
        )
    elif cursor_control_mode == "absolute":
        smoother = build_smoothing_filter(smoothing_config)
    else:
        raise ValueError(f"Unsupported cursor control mode: {cursor_control_mode}")

    blink_backend = str(blink_config.get("backend", "dummy")).lower()
    if blink_backend == "ear":
        # Blink frames last only a few camera frames, so EAR needs fresh landmarks every frame.
        detection_config = {**detection_config, "reuse_frames": 0}
        if str(detection_config.get("detector_backend", detection_config.get("backend", "auto"))).lower() in {
            "opencv",
            "dummy",
        }:
            detection_config["detector_backend"] = "mediapipe"
            detection_config["backend"] = "mediapipe"
    detector = build_detector(detection_config)
    blink_model = build_blink_model(blink_config)
    if isinstance(blink_model, EarBlinkModel) and not isinstance(detector, MediaPipeFaceMeshDetector):
        print(
            "EAR blink backend needs the MediaPipe detector, which is unavailable; "
            "falling back to dummy blink. Run: python scripts\\prepare_eyetrax_model.py --download-face-landmarker"
        )
        blink_model = KeyboardDummyBlinkModel()

    dwell_selector = None
    if bool(cursor_config.get("dwell_enabled", False)):
        dwell_selector = DwellSelector(
            dwell_time_ms=int(cursor_config.get("dwell_time_ms", 900)),
            radius_px=int(cursor_config.get("dwell_radius_px", 35)),
            anchor=str(cursor_config.get("dwell_anchor", "first")),
        )

    return RealtimeVisiMovePipeline(
        camera=WebcamCamera(
            config=camera_config,
            resize_width=performance_config.get("resize_width"),
        ),
        detector=detector,
        gaze_model=build_gaze_model(build_gaze_backend_config(config)),
        blink_model=blink_model,
        blink_state_machine=BlinkStateMachine(
            BlinkStateMachineConfig(
                closed_threshold=float(blink_config.get("closed_threshold", 0.65)),
                min_blink_ms=int(blink_config.get("min_blink_ms", 150)),
                max_blink_ms=int(blink_config.get("max_blink_ms", 600)),
                long_blink_ms=int(blink_config.get("long_blink_ms", 800)),
                double_blink_gap_ms=int(blink_config.get("double_blink_gap_ms", 450)),
                click_cooldown_ms=int(blink_config.get("click_cooldown_ms", 1000)),
                open_threshold=_optional_float(blink_config.get("open_threshold")),
                merge_gap_ms=int(blink_config.get("merge_gap_ms", 0)),
                long_blink_event=ClickEvent(
                    str(blink_config.get("long_blink_event", "right_click"))
                ),
            )
        ),
        mapper=build_calibration_mapper(calibration_config),
        smoother=smoother,
        cursor=cursor,
        performance=PipelinePerformanceMonitor(),
        config=RealtimePipelineConfig(
            show_preview=bool(pipeline_config.get("show_preview", True)),
            dry_run=dry_run,
            report_interval_seconds=float(performance_config.get("log_interval_seconds", 1)),
            show_debug=bool(pipeline_config.get("show_debug", False)),
            debug_interval_seconds=float(pipeline_config.get("debug_interval_seconds", 0.5)),
            duration_seconds=_optional_float(pipeline_config.get("duration_seconds")),
            snap_radius_px=int(cursor_config.get("snap_radius_px", 200)),
            adaptive_recalibration=bool(config.get("landmark", {}).get("adaptive_recalibration", False)),
            cursor_enabled=bool(cursor_config.get("enabled", False)) and not dry_run,
            calibration_quality=str(calibration_config.get("quality", "unknown")),
            calibration_warnings=tuple(str(warning) for warning in calibration_config.get("warnings", [])),
            allow_unstable_live_gaze=bool(pipeline_config.get("allow_unstable_live_gaze", False)),
            block_cursor_when_outside_calibration_domain=bool(
                calibration_config.get("block_cursor_when_outside_calibration_domain", True)
            ),
            live_domain_violation_ratio_threshold=float(
                calibration_config.get("live_domain_violation_ratio_threshold", 0.30)
            ),
            live_domain_window_size=int(calibration_config.get("live_domain_window_size", 30)),
            axis_adjustment=build_axis_adjustment_config(calibration_config),
            cursor_control_mode=cursor_control_mode,
            control_file=os.environ.get("VISIMOVE_CONTROL_FILE"),
            blink_click_enabled=bool(blink_config.get("click_enabled", False)),
            blink_click_ms=float(blink_config.get("click_closed_ms", 1500)),
            blink_freeze_enabled=bool(blink_config.get("freeze_cursor_during_blink", True)),
            blink_freeze_threshold=float(blink_config.get("freeze_cursor_threshold", 0.35)),
            blink_freeze_release_ms=int(blink_config.get("freeze_cursor_release_ms", 150)),
        ),
        dwell_selector=dwell_selector,
        head_drift_monitor=build_head_drift_monitor(calibration_config),
        # Element lookup only matters when real clicks happen.
        snap_element_at=uia_element_at() if bool(cursor_config.get("snap_to_targets", False)) and not dry_run else None,
        pause_toggle=GazeToggle(
            top_centre_rect(screen_bounds.width),
            hold_seconds=float(cursor_config.get("pause_button_hold_seconds", 2.0)),
        )
        if bool(cursor_config.get("pause_button_enabled", True)) and bool(cursor_config.get("enabled", False)) and not dry_run
        else None,
        zoom_click=ZoomClick(
            screen_bounds.width,
            screen_bounds.height,
            zoom=float(cursor_config.get("zoom_factor", 4.0)),
            timeout_seconds=float(cursor_config.get("zoom_timeout_seconds", 8.0)),
            display_margin=float(cursor_config.get("zoom_display_margin", 0.0)),
            levels=int(cursor_config.get("zoom_levels", 1)),
            click_buttons=bool(cursor_config.get("zoom_click_buttons", False)),
            dwell_radius_px=int(cursor_config["zoom_dwell_radius_px"]) if cursor_config.get("zoom_dwell_radius_px") else None,
        )
        if bool(cursor_config.get("zoom_click", False)) and not dry_run
        else None,
    )


def build_head_drift_monitor(config: dict[str, Any]) -> HeadDriftMonitor | None:
    """Return a monitor when drift protection is enabled and the profile has a face baseline."""
    drift_config = build_head_drift_config(config)
    profile_path = config.get("profile_path")
    if not drift_config.enabled or not profile_path:
        return None
    try:
        profile = load_calibration_profile(str(profile_path))
    except (OSError, KeyError, ValueError, RuntimeError):
        return None
    baseline = face_baseline_from_metrics(profile.quality_metrics)
    if baseline is None:
        return None
    return HeadDriftMonitor(baseline, drift_config)


def build_axis_adjustment_config(config: dict[str, Any]) -> AxisAdjustmentConfig:
    return AxisAdjustmentConfig(
        horizontal_gain=float(config.get("horizontal_gain", 1.0)),
        vertical_gain=float(config.get("vertical_gain", 1.0)),
        horizontal_offset=float(config.get("horizontal_offset", 0.0)),
        vertical_offset=float(config.get("vertical_offset", 0.0)),
        enabled=bool(config.get("center_bias_correction", True)),
        edge_reach_enabled=bool(config.get("edge_reach_enabled", False)),
        edge_margin_px=int(config.get("edge_margin_px", 0)),
        edge_boost_enabled=bool(config.get("edge_boost_enabled", False)),
        edge_boost_gamma=float(config.get("edge_boost_gamma", 0.80)),
        source_min_x=_optional_float(config.get("edge_source_min_x")),
        source_max_x=_optional_float(config.get("edge_source_max_x")),
        source_min_y=_optional_float(config.get("edge_source_min_y")),
        source_max_y=_optional_float(config.get("edge_source_max_y")),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_calibration_mapper(config: dict[str, Any]) -> CalibrationMapper:
    profile_path = config.get("profile_path")
    if not profile_path:
        return CalibrationMapper()
    try:
        profile = load_calibration_profile(str(profile_path))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Calibration profile could not be loaded; using normalized fallback mapper. {exc}")
        return CalibrationMapper()
    try:
        mapper = CalibrationMapper.from_profile(profile)
        mapper.clamp_raw_input_to_calibration_domain = bool(
            config.get("clamp_raw_input_to_calibration_domain", True)
        )
        mapper.clamp_raw_input_to_mapping_domain = bool(
            config.get("clamp_raw_input_to_mapping_domain", True)
        )
        mapper.raw_domain_margin = float(
            config.get("landmark_raw_domain_margin", 0.15)
            if profile.gaze_backend == "landmark"
            else config.get("raw_domain_margin", 0.05)
        )
        return mapper
    except (KeyError, ValueError, RuntimeError) as exc:
        print(f"Calibration mapping parameters are invalid; using normalized fallback mapper. {exc}")
        return CalibrationMapper(screen_width=profile.screen_width, screen_height=profile.screen_height)


def _fmt_optional(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def _format_domain(mapping_debug: MappingDebugInfo) -> str:
    domain = mapping_debug.raw_domain
    if domain is None:
        return "unavailable"
    return (
        f"x[{domain.raw_x_min:.3f},{domain.raw_x_max:.3f}]"
        f",y[{domain.raw_y_min:.3f},{domain.raw_y_max:.3f}]"
    )


def _format_violations(violations: tuple[str, ...]) -> str:
    return "none" if not violations else ",".join(violations)


def _format_gaze_filter_debug(metadata: dict[str, Any]) -> str:
    unfiltered = metadata.get("unfiltered_raw_prediction")
    if unfiltered is None:
        return ""
    try:
        raw_x = float(unfiltered[0])
        raw_y = float(unfiltered[1])
        window = int(metadata.get("temporal_median_window", 1))
    except (TypeError, ValueError, IndexError):
        return ""
    return f"unfiltered_raw_gaze=({raw_x:.3f},{raw_y:.3f}) raw_median_window={window} "


def _format_gaze_native_debug(metadata: dict[str, Any]) -> str:
    native = metadata.get("native_prediction")
    if native is None:
        return ""
    try:
        native_x = float(native[0])
        native_y = float(native[1])
    except (TypeError, ValueError, IndexError):
        return ""
    units = str(metadata.get("native_prediction_units", "unknown"))
    return f"native_gaze=({native_x:.3f},{native_y:.3f}) native_units={units} "


def build_gaze_backend_config(config: dict[str, Any]) -> dict[str, Any]:
    gaze_config = dict(config.get("gaze", {}))
    backend = str(gaze_config.get("gaze_backend", gaze_config.get("backend", "dummy"))).lower()
    backend_config = dict(config.get(backend, {}))
    merged = {**backend_config, **gaze_config}
    if backend in {"eyetrax", "gazefollower", "mobilegaze"}:
        model_path = gaze_config.get("model_path")
        if model_path in {None, "", "null"} and backend_config.get("model_path"):
            merged["model_path"] = backend_config["model_path"]
    if backend == "landmark" and merged.get("model_path") in {None, "", "null"}:
        profile_path = config.get("calibration", {}).get("profile_path")
        merged["model_path"] = str(landmark_model_path(profile_path)) if profile_path else None
    return merged


def build_smoothing_filter(config: dict[str, Any]) -> Any:
    smoother = _build_base_smoothing_filter(config)
    if bool(config.get("fixation_hold_enabled", False)):
        return FixationHoldFilter(
            smoother,
            radius_px=float(config.get("fixation_hold_radius_px", 120)),
            confirm_frames=int(config.get("fixation_hold_confirm_frames", 3)),
            glide=float(config.get("fixation_hold_glide", 1.0)),
        )
    return smoother


def _build_base_smoothing_filter(config: dict[str, Any]) -> Any:
    filter_name = str(config.get("filter", "ema")).lower()
    max_jump_pixels = float(config.get("max_jump_pixels", 180))

    if filter_name in {"ema", "exponential"}:
        return EmaFilter(
            alpha=float(config.get("ema_alpha", config.get("alpha", 0.35))),
            max_jump_pixels=max_jump_pixels,
        )
    if filter_name == "deadzone":
        return DeadzoneFilter(
            radius=float(config.get("deadzone_radius", 8)),
            max_jump_pixels=max_jump_pixels,
        )
    if filter_name == "fixation":
        return FixationFilter(
            fixation_duration_ms=int(config.get("fixation_duration_ms", 180)),
            fixation_radius=float(config.get("fixation_radius", 18)),
            max_jump_pixels=max_jump_pixels,
        )
    if filter_name == "adaptive":
        return AdaptiveSmoothingFilter(
            fast_alpha=float(config.get("adaptive_fast_alpha", 0.38)),
            slow_alpha=float(config.get("adaptive_slow_alpha", 0.025)),
            fixation_radius=float(config.get("adaptive_fixation_radius", 90)),
            release_radius=float(config.get("adaptive_release_radius", 220)),
            fixation_hold_ms=int(config.get("adaptive_fixation_hold_ms", 180)),
            max_jump_pixels=max_jump_pixels,
            jump_confirm_radius=float(config.get("adaptive_jump_confirm_radius", 180)),
            jump_confirm_samples=int(config.get("adaptive_jump_confirm_samples", 2)),
            screen_width=_optional_float(config.get("screen_width")),
            screen_height=_optional_float(config.get("screen_height")),
            edge_snap_margin=float(config.get("adaptive_edge_snap_margin", 32)),
            edge_fast_alpha=float(config.get("adaptive_edge_fast_alpha", 0.65)),
        )
    if filter_name in {"one_euro", "1euro"}:
        return OneEuroFilter2D(
            min_cutoff=float(config.get("one_euro_min_cutoff", 0.35)),
            beta=float(config.get("one_euro_beta", 0.0001)),
            derivative_cutoff=float(config.get("one_euro_derivative_cutoff", 1.0)),
            max_dt_seconds=float(config.get("one_euro_max_dt_seconds", 0.20)),
            max_speed_px_per_sec=float(config.get("one_euro_max_speed_px_per_sec", 1600)),
            max_acceleration_px_per_sec2=float(
                config.get("one_euro_max_acceleration_px_per_sec2", 5000)
            ),
        )
    if filter_name == "kalman":
        return KalmanFilter2D(
            process_noise=float(config.get("kalman_process_noise", 0.01)),
            measurement_noise=float(config.get("kalman_measurement_noise", 4.0)),
            max_jump_pixels=max_jump_pixels,
        )
    raise ValueError(f"Unsupported smoothing filter: {filter_name}")


def _format_smoothing_state(smoother: Any) -> str:
    debug_state = getattr(smoother, "debug_state", None)
    if callable(debug_state):
        return str(debug_state())
    return "n/a"


def build_detector(config: dict[str, Any]) -> BaseDetector:
    backend = str(config.get("detector_backend", config.get("backend", "auto"))).lower()
    reuse_frames = int(config.get("reuse_frames", 2))

    if backend == "dummy":
        return DummyDetector()
    if backend == "opencv":
        return OpenCvHaarDetector(reuse_frames=reuse_frames)
    if backend == "auto":
        detector = _try_build_mediapipe_detector(config, reuse_frames, quiet=True)
        if detector is not None:
            return detector
        return OpenCvHaarDetector(reuse_frames=reuse_frames)
    if backend == "yolo":
        try:
            return YoloDetector(
                model_path=str(config.get("yolo_model_path", "")),
                confidence_threshold=float(config.get("yolo_confidence_threshold", 0.4)),
                image_size=int(config.get("yolo_image_size", 640)),
                device=str(config.get("yolo_device", "cpu")),
                detect_every_n_frames=int(config.get("yolo_detect_every_n_frames", 3)),
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"YOLO detector unavailable; falling back to MediaPipe/OpenCV. {exc}")
            detector = _try_build_mediapipe_detector(config, reuse_frames, quiet=False)
            return detector if detector is not None else OpenCvHaarDetector(reuse_frames=reuse_frames)
    if backend == "mediapipe":
        detector = _try_build_mediapipe_detector(config, reuse_frames, quiet=False)
        return detector if detector is not None else OpenCvHaarDetector(reuse_frames=reuse_frames)
    raise ValueError(f"Unsupported detector backend: {backend}")


def _try_build_mediapipe_detector(
    config: dict[str, Any],
    reuse_frames: int,
    quiet: bool,
) -> BaseDetector | None:
    try:
        return MediaPipeFaceMeshDetector(
            min_detection_confidence=float(config.get("min_face_confidence", 0.6)),
            min_tracking_confidence=float(config.get("min_tracking_confidence", 0.6)),
            reuse_frames=reuse_frames,
            face_landmarker_model_path=config.get("face_landmarker_model_path"),
        )
    except RuntimeError as exc:
        if not quiet:
            print(f"MediaPipe detector unavailable; falling back to OpenCV Haar detector. {exc}")
        return None


def build_blink_model(config: dict[str, Any]) -> BlinkModel:
    backend = str(config.get("backend", "dummy")).lower()
    if backend == "dummy":
        return KeyboardDummyBlinkModel()

    if backend == "ear":
        return EarBlinkModel(
            EarBlinkModelConfig(
                ear_threshold=float(config.get("ear_threshold", 0.21)),
                open_ratio=float(config.get("ear_open_ratio", 0.90)),
                closed_ratio=float(config.get("ear_closed_ratio", 0.60)),
                warmup_frames=int(config.get("ear_warmup_frames", 15)),
                baseline_alpha=float(config.get("ear_baseline_alpha", 0.02)),
                combine=str(config.get("ear_combine", "min")).lower(),
            )
        )

    if backend == "onnx":
        model_path = config.get("model_path")
        if not model_path:
            print("Blink ONNX model path is not configured; falling back to dummy blink model.")
            return KeyboardDummyBlinkModel()
        try:
            return OnnxBlinkModel(
                OnnxBlinkModelConfig(
                    model_path=str(model_path),
                    input_width=int(config.get("input_width", 64)),
                    input_height=int(config.get("input_height", 64)),
                    normalize_mean=float(config.get("normalize_mean", 0.5)),
                    normalize_std=float(config.get("normalize_std", 0.5)),
                )
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"Blink ONNX model unavailable; falling back to dummy blink model. {exc}")
            return KeyboardDummyBlinkModel()

    if backend == "ocec":
        try:
            return OcecBlinkAdapter()
        except RuntimeError as exc:
            print(f"OCEC blink backend unavailable; falling back to dummy blink model. {exc}")
            return KeyboardDummyBlinkModel()

    raise ValueError(f"Unsupported blink backend: {backend}")


def build_gaze_model(config: dict[str, Any]) -> BaseGazeModel:
    backend = str(config.get("gaze_backend", config.get("backend", "dummy"))).lower()
    model_path = config.get("model_path")
    fallback_to_dummy = bool(config.get("fallback_to_dummy", True))
    if backend == "dummy":
        return MovingDummyGazeModel()

    if backend == "eyetrax":
        try:
            model = EyeTraxAdapter.from_config(config)
            print("EyeTrax backend selected and preflight checks passed.")
            return model
        except (GazeBackendUnavailable, RuntimeError) as exc:
            print(f"EyeTrax backend unavailable. {exc}")
            if fallback_to_dummy:
                print("Falling back to dummy gaze model.")
                return MovingDummyGazeModel(
                    metadata={
                        "fallback": True,
                        "requested_backend": backend,
                        "unavailable_reason": str(exc),
                    }
                )
            raise

    if backend == "gazefollower":
        try:
            model = GazeFollowerAdapter.from_config(config)
            print("GazeFollower backend selected and preflight checks passed.")
            return model
        except (GazeBackendUnavailable, RuntimeError) as exc:
            print(f"GazeFollower backend unavailable. {exc}")
            if fallback_to_dummy:
                print("Falling back to dummy gaze model.")
                return MovingDummyGazeModel(
                    metadata={
                        "fallback": True,
                        "requested_backend": backend,
                        "unavailable_reason": str(exc),
                    }
            )
            raise

    if backend == "landmark":
        try:
            model = LandmarkGazeAdapter.from_config(config)
            print("Landmark gaze backend selected and its calibrated model loaded.")
            return model
        except (GazeBackendUnavailable, RuntimeError) as exc:
            print(f"Landmark gaze backend unavailable. {exc}")
            if fallback_to_dummy:
                print("Falling back to dummy gaze model.")
                return MovingDummyGazeModel(
                    metadata={"fallback": True, "requested_backend": backend, "unavailable_reason": str(exc)}
                )
            raise

    if backend == "mobilegaze":
        try:
            model = MobileGazeAdapter.from_config(config)
            print("MobileGaze backend selected and preflight checks passed.")
            return model
        except (GazeBackendUnavailable, RuntimeError) as exc:
            print(f"MobileGaze backend unavailable. {exc}")
            if fallback_to_dummy:
                print("Falling back to dummy gaze model.")
                return MovingDummyGazeModel(
                    metadata={
                        "fallback": True,
                        "requested_backend": backend,
                        "unavailable_reason": str(exc),
                    }
                )
            raise

    adapter_map: dict[str, type[BaseGazeModel]] = {
    }
    adapter_class = adapter_map.get(backend)
    if adapter_class is None:
        raise ValueError(f"Unsupported gaze backend: {backend}")

    try:
        return adapter_class(model_path=str(model_path) if model_path else None)  # type: ignore[call-arg]
    except (GazeBackendUnavailable, RuntimeError) as exc:
        print(f"{backend} gaze backend unavailable. {exc}")
        if fallback_to_dummy:
            print("Falling back to dummy gaze model.")
            return MovingDummyGazeModel(
                metadata={
                    "fallback": True,
                    "requested_backend": backend,
                    "unavailable_reason": str(exc),
                }
            )
        raise
