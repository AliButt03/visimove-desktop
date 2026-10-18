"""Cursor-disabled live validation against held-out on-screen targets.

Shows a full-screen sequence of targets that were not used for calibration, runs the same
real-time pipeline as run_tracking.py (cursor always disabled), and reports per-target accuracy,
fixation jitter, dwell feasibility, safety-gate activity, and processing FPS.

No camera frames are saved. The JSON report contains only coordinates and statistics.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import tkinter as tk
from time import monotonic
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for path in (SRC_ROOT, SCRIPTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_tracking
from visimove.calibration.live_validation import (
    TargetReport,
    ValidationSample,
    report_to_dict,
    summarize_run,
    summarize_target,
    validation_targets,
)
from visimove.config import load_config
from visimove.gaze.landmark_features import eyetrax_features, landmark_features
from visimove.pipeline.realtime_pipeline import build_realtime_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate live gaze tracking with the cursor disabled.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--gaze-backend", default="mobilegaze")
    parser.add_argument("--detector-backend", default="mediapipe")
    parser.add_argument("--blink-backend", default=None)
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--calibration-profile", default=None)
    parser.add_argument("--intro-ms", type=int, default=4000, help="Countdown before the first target.")
    parser.add_argument("--stabilize-ms", type=int, default=1000, help="Ignored settling time per target.")
    parser.add_argument("--collect-ms", type=int, default=2500, help="Measured time per target.")
    parser.add_argument("--hit-radius-px", type=float, default=150.0)
    parser.add_argument("--output", default=None, help="JSON report path. Defaults to data/logs/.")
    args = parser.parse_args()

    tracking_argv = [
        "--config", args.config,
        "--gaze-backend", args.gaze_backend,
        "--detector-backend", args.detector_backend,
        "--no-preview",
    ]
    if args.blink_backend:
        tracking_argv += ["--blink-backend", args.blink_backend]
    if args.camera_index is not None:
        tracking_argv += ["--camera-index", str(args.camera_index)]
    if args.calibration_profile:
        tracking_argv += ["--calibration-profile", args.calibration_profile]
    # Never pass --enable-cursor: validation must not move or click the real pointer.
    tracking_args = run_tracking.build_arg_parser().parse_args(tracking_argv)

    config = load_config(tracking_args.config, "config/performance.yaml")
    run_tracking.apply_cli_overrides(config, tracking_args)
    startup = run_tracking.build_startup_summary(config, tracking_args)
    run_tracking.apply_calibration_runtime_metadata(config, startup)
    startup = run_tracking.build_startup_summary(config, tracking_args)
    run_tracking.print_startup_summary(startup)
    run_tracking.print_calibration_warnings(startup)
    if startup.get("calibration_mismatch_reasons"):
        print("WARNING: calibration mismatch; results will not reflect a usable cursor session.")

    config.setdefault("cursor", {})["enabled"] = False
    config.setdefault("pipeline", {})["dry_run"] = True
    pipeline = build_realtime_pipeline(config)
    cursor_config = config.get("cursor", {})

    session = ValidationSession(
        pipeline=pipeline,
        intro_seconds=args.intro_ms / 1000.0,
        stabilize_seconds=args.stabilize_ms / 1000.0,
        collect_seconds=args.collect_ms / 1000.0,
        dwell_time_ms=int(cursor_config.get("dwell_time_ms", 1200)),
        dwell_radius_px=int(cursor_config.get("dwell_radius_px", 35)),
        dwell_anchor=str(cursor_config.get("dwell_anchor", "first")),
        hit_radius_px=args.hit_radius_px,
    )
    pipeline.camera.open()
    try:
        session.run()
    finally:
        pipeline.camera.close()

    summary = summarize_run(
        session.reports,
        session.screen_width,
        session.screen_height,
        elapsed_seconds=session.processing_seconds,
        processed_frames=session.processed_frames,
        hit_radius_px=args.hit_radius_px,
    )
    print_report(session.reports, summary, session.cancelled)

    output = Path(args.output) if args.output else (
        PROJECT_ROOT / "data" / "logs" / f"live_validation_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "created": datetime.now().isoformat(timespec="seconds"),
                "cancelled": session.cancelled,
                "calibration_profile": startup.get("calibration_profile_path"),
                "calibration_quality": startup.get("calibration_quality"),
                "screen": [session.screen_width, session.screen_height],
                "timing_ms": {
                    "stabilize": args.stabilize_ms,
                    "collect": args.collect_ms,
                },
                "summary": summary,
                "targets": [report_to_dict(report) for report in session.reports],
                "target_positions": [[t.x, t.y] for t in session.targets],
                "smoothing": config.get("smoothing", {}),
                "trace": session.trace,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nReport saved: {output}")


class ValidationSession:
    def __init__(
        self,
        pipeline: Any,
        intro_seconds: float,
        stabilize_seconds: float,
        collect_seconds: float,
        dwell_time_ms: int,
        dwell_radius_px: int,
        hit_radius_px: float,
        dwell_anchor: str = "first",
    ) -> None:
        self.pipeline = pipeline
        self.screen_width = pipeline.mapper.screen_width
        self.screen_height = pipeline.mapper.screen_height
        self.targets = validation_targets(self.screen_width, self.screen_height)
        self.intro_seconds = intro_seconds
        self.stabilize_seconds = stabilize_seconds
        self.collect_seconds = collect_seconds
        self.dwell_time_ms = dwell_time_ms
        self.dwell_radius_px = dwell_radius_px
        self.dwell_anchor = dwell_anchor
        self.hit_radius_px = hit_radius_px
        self.reports: list[TargetReport] = []
        self.trace: list[dict[str, Any]] = []
        self.cancelled = False
        self.processed_frames = 0
        self.processing_seconds = 0.0
        self._index = -1
        self._phase = "intro"
        self._phase_started_at = 0.0
        self._samples: list[ValidationSample] = []

    def run(self) -> None:
        self.root = tk.Tk()
        self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", True)
        self.root.configure(background="black", cursor="none")
        self.root.bind("<Escape>", lambda _event: self._cancel())
        self.canvas = tk.Canvas(self.root, background="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._phase_started_at = monotonic()
        self._draw()
        self.root.after(1, self._tick)
        self.root.mainloop()

    def _tick(self) -> None:
        if self._phase == "done":
            return
        webcam_frame = self.pipeline.camera.read()
        if webcam_frame is None:
            print("Webcam returned no frame; stopping validation.")
            self._cancel()
            return
        now = monotonic()
        started = monotonic()
        # Frames are processed during the intro and settling phases too, so EAR baselines and
        # smoothing state warm up exactly as they would in a normal tracking session.
        result = self.pipeline.process_frame(webcam_frame.frame, now)
        self.processing_seconds += monotonic() - started
        self.processed_frames += 1
        if self._phase in {"stabilize", "collect"}:
            # Per-frame coordinates (no images) so smoothing and dwell can be replayed offline.
            adjusted = result.axis_adjustment.after
            self.trace.append(
                {
                    "target": self._index,
                    "phase": self._phase,
                    "t": now,
                    "adjusted": [adjusted.x, adjusted.y],
                    "smoothed": [result.smoothed.x, result.smoothed.y],
                    "safety_ok": result.safety_target_visible,
                    "blink_hold": result.blink_hold,
                    "raw": [float(result.gaze.raw_x), float(result.gaze.raw_y)],
                    "features": landmark_features(_normalized_landmarks(result.detection)),
                    "eyetrax": eyetrax_features(_normalized_landmarks(result.detection))
                    if self._phase == "collect"
                    else None,
                }
            )

        elapsed = now - self._phase_started_at
        if self._phase == "intro" and elapsed >= self.intro_seconds:
            self._advance(now)
        elif self._phase == "stabilize" and elapsed >= self.stabilize_seconds:
            self._phase = "collect"
            self._phase_started_at = now
            self._draw()
        elif self._phase == "collect":
            self._samples.append(
                ValidationSample(
                    timestamp=now,
                    smoothed_x=result.smoothed.x,
                    smoothed_y=result.smoothed.y,
                    raw_x=float(result.gaze.raw_x),
                    raw_y=float(result.gaze.raw_y),
                    face_found=bool(result.detection.found),
                    safety_ok=result.safety_target_visible,
                    blink_hold=result.blink_hold,
                    domain_outside=result.mapping_debug.raw_domain_status == "outside",
                    head_drifted=result.head_drift.blocks_cursor,
                    head_shift=result.head_drift.center_shift,
                    head_scale=result.head_drift.scale_ratio,
                )
            )
            if elapsed >= self.collect_seconds:
                self._finish_target()
                self._advance(now)
        if self._phase != "done":
            self.root.after(1, self._tick)

    def _advance(self, now: float) -> None:
        self._index += 1
        self._samples = []
        if self._index >= len(self.targets):
            self._phase = "done"
            self.root.destroy()
            return
        self._phase = "stabilize"
        self._phase_started_at = now
        self._draw()

    def _finish_target(self) -> None:
        target = self.targets[self._index]
        report = summarize_target(
            target,
            self._samples,
            dwell_time_ms=self.dwell_time_ms,
            dwell_radius_px=self.dwell_radius_px,
            hit_radius_px=self.hit_radius_px,
            dwell_anchor=self.dwell_anchor,
        )
        self.reports.append(report)
        print(f"  {format_target_line(report)}")

    def _cancel(self) -> None:
        self.cancelled = True
        self._phase = "done"
        self.root.destroy()

    def _draw(self) -> None:
        self.canvas.delete("all")
        width, height = self.screen_width, self.screen_height
        if self._phase == "intro":
            lines = (
                "VisiMove live validation (cursor disabled)",
                "Sit as you did for calibration and keep your head still.",
                f"Look at each dot until it moves. {len(self.targets)} targets. Esc cancels.",
            )
            for offset, text in enumerate(lines):
                self.canvas.create_text(
                    width // 2, height // 2 - 50 + offset * 50, text=text, fill="white", font=("Segoe UI", 22)
                )
            return
        target = self.targets[self._index]
        collecting = self._phase == "collect"
        radius = 14
        self.canvas.create_oval(
            target.x - radius,
            target.y - radius,
            target.x + radius,
            target.y + radius,
            fill="#00d084" if collecting else "#f5a623",
            outline="white",
            width=3,
        )
        self.canvas.create_oval(target.x - 3, target.y - 3, target.x + 3, target.y + 3, fill="black", outline="")
        self.canvas.create_text(
            width // 2,
            height // 2,
            text=f"{self._index + 1}/{len(self.targets)}",
            fill="#555555",
            font=("Segoe UI", 16),
        )


def _normalized_landmarks(detection: Any) -> list[Any]:
    landmarks = getattr(detection, "landmarks", None)
    return list(landmarks.get("normalized", [])) if isinstance(landmarks, dict) else []


def format_target_line(report: TargetReport) -> str:
    if report.error_px is None:
        return (
            f"{report.name:<20} no usable samples "
            f"(face={report.face_ratio:.0%} blocked={report.safety_block_ratio:.0%} "
            f"blink_hold={report.blink_hold_ratio:.0%})"
        )
    dwell = f"{report.dwell_ms:.0f}ms/{report.dwell_error_px:.0f}px" if report.dwell_fired else "no"
    return (
        f"{report.name:<20} err={report.error_px:6.0f}px "
        f"(dx={report.error_x_px:+5.0f} dy={report.error_y_px:+5.0f}) "
        f"jitter_rms={report.jitter_rms_px:5.0f}px p95={report.jitter_p95_px:5.0f}px "
        f"usable={report.usable_frames}/{report.frames} blocked={report.safety_block_ratio:.0%} "
        f"blink_hold={report.blink_hold_ratio:.0%} dwell={dwell} "
        f"raw=({report.raw_median_x:.3f},{report.raw_median_y:.3f})"
    )


def print_report(reports: list[TargetReport], summary: dict[str, Any], cancelled: bool) -> None:
    print("\nLive validation results" + (" (CANCELLED - partial)" if cancelled else ""))
    for report in reports:
        print(f"  {format_target_line(report)}")
    print("\nSummary")
    for key, value in summary.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
