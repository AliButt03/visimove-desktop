from __future__ import annotations

import tkinter as tk
import json
from dataclasses import dataclass, replace
from pathlib import Path
from math import isfinite, pi, sin
from time import monotonic
from typing import Protocol

from visimove.calibration.calibration_points import CalibrationPoint, generate_calibration_points
from visimove.calibration.calibration_quality import CalibrationQualityReport, analyze_calibration_quality
from visimove.calibration.calibration_store import CalibrationSample, new_profile, save_calibration_profile
from visimove.calibration.head_drift import summarize_face_baseline
from visimove.gaze.landmark_gaze import LandmarkRidgeModel, append_history, landmark_history_path, landmark_model_path, load_history
from visimove.calibration.holdout import (
    HoldoutEvaluation,
    generate_holdout_points,
    holdout_quality,
    select_mapping_by_holdout,
    worse_quality,
)
from visimove.calibration.mapper import CalibrationMapper
from visimove.calibration.mapping_diagnostics import calibration_point_means
from visimove.calibration.mapping_diagnostics import diagnose_profile_mapping, diagnostics_to_metrics
from visimove.calibration.mapping_model import create_mapping_model
from visimove.gaze.gaze_output import GazeResult
from visimove.utils.screen import get_screen_bounds


@dataclass(frozen=True)
class CalibrationUiConfig:
    mode: str = "9"
    camera_index: int = 0
    output_path: str = "data/calibration/user_profile.json"
    mapping_model_type: str = "ridge"
    mapping_fit_strategy: str = "point_means"
    stabilization_seconds: float = 0.75
    sample_seconds: float = 1.7
    stabilization_ms: int = 800
    collection_ms: int = 2500
    min_valid_samples_per_point: int = 15
    max_collection_ms_per_point: int = 4500
    sample_interval_ms: int = 0
    gaze_backend: str = "dummy"
    detector_backend: str = "auto"
    blink_backend: str = "dummy"
    backend_metadata: dict[str, str] | None = None
    min_confidence: float = 0.5
    verbose_quality: bool = False
    # Held-out check points after the training targets select the mapper and judge quality.
    holdout_enabled: bool = False
    holdout_candidates: tuple[str, ...] = ("grid", "affine")
    holdout_min_points: int = 3
    holdout_good_px: float = 200.0
    holdout_acceptable_px: float = 300.0
    # Poor/needs_review candidates go to a rejected file instead of replacing the active profile.
    protect_active_profile: bool = False
    min_face_width: float = 0.20
    # Inset of the outer calibration rows/columns as a fraction of the screen.
    point_margin: float = 0.12
    landmark_ridge_alpha: float = 100.0
    # Smooth-pursuit training instead of static dots (landmark backend); 0 disables.
    pursuit_seconds: float = 0.0
    # Quick drift correction: 5 dots refit only the affine stage on the stored landmark model.
    recentre: bool = False
    pursuit_lag_ms: int = 100
    pursuit_margin: float = 0.05


UNUSABLE_QUALITIES = frozenset({"poor", "needs_review"})


def rejected_profile_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.rejected{output_path.suffix}")


@dataclass(frozen=True)
class _FittedMapping:
    model_type: str
    parameters: dict[str, object]


class CalibrationGazeProvider(Protocol):
    def read_gaze(self) -> GazeResult | None: ...
    def close(self) -> None: ...


class MousePositionGazeProvider:
    """Temporary calibration input until the real gaze backend is connected."""

    def __init__(self, root: tk.Tk, screen_width: int, screen_height: int) -> None:
        self.root = root
        self.screen_width = screen_width
        self.screen_height = screen_height

    def read_gaze(self) -> GazeResult:
        x = self.root.winfo_pointerx() / max(1, self.screen_width - 1)
        y = self.root.winfo_pointery() / max(1, self.screen_height - 1)
        return GazeResult(
            raw_x=max(0.0, min(1.0, x)),
            raw_y=max(0.0, min(1.0, y)),
            confidence=1.0,
            metadata={"backend": "dummy"},
        )

    def close(self) -> None:
        return None


class CalibrationUi:
    def __init__(self, config: CalibrationUiConfig, provider: CalibrationGazeProvider | None = None) -> None:
        self.config = config
        bounds = get_screen_bounds()
        self.screen_width = bounds.width
        self.screen_height = bounds.height
        self.points = generate_calibration_points(
            mode=config.mode,
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            margin=config.point_margin,
        )
        if config.pursuit_seconds > 0:
            # Pursuit replaces the static training targets; check points stay static.
            self.points = []
        self.training_point_count = len(self.points)
        if config.holdout_enabled:
            self.points += generate_holdout_points(self.screen_width, self.screen_height, len(self.points))
        self.samples: list[CalibrationSample] = []
        self.holdout_samples: list[CalibrationSample] = []
        # Per-sample raw gaze and landmark features (no images), saved beside the profile.
        self.sample_diagnostics: list[dict[str, object]] = []
        self.landmark_model: LandmarkRidgeModel | None = None
        self.current_index = 0
        self.phase = "pursuit" if config.pursuit_seconds > 0 else "stabilize"
        self.phase_started_at = monotonic()
        self._last_sample_at = 0.0
        self._finished = False

        self.root = tk.Tk()
        self.root.attributes("-fullscreen", True)
        self.root.configure(background="black")
        self.root.bind("<Escape>", lambda _event: self._cancel())
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)
        self.canvas = tk.Canvas(self.root, background="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.provider = provider or MousePositionGazeProvider(self.root, self.screen_width, self.screen_height)

    def run(self) -> None:
        self._draw_current_point()
        self.root.after(16, self._tick)
        self.root.mainloop()

    def _tick(self) -> None:
        if self.current_index >= len(self.points):
            self._finish()
            return

        now = monotonic()
        if self.phase == "pursuit":
            self._tick_pursuit(now)
            self.root.after(16, self._tick)
            return
        if self.phase == "stabilize":
            if now - self.phase_started_at >= self._stabilization_seconds:
                self.phase = "sample"
                self.phase_started_at = now
                self._last_sample_at = 0.0
        elif self.phase == "sample":
            point = self.points[self.current_index]
            if self._should_sample(now):
                self._last_sample_at = now
                gaze = self.provider.read_gaze()
            else:
                gaze = None
            if gaze is not None and self._is_usable_gaze(gaze):
                self._record_sample(gaze, (point.screen_x, point.screen_y), now)
            elapsed = now - self.phase_started_at
            valid_count = self._valid_sample_count_for_point(point)
            has_minimum_after_collection = (
                elapsed >= self._collection_seconds
                and valid_count >= self.config.min_valid_samples_per_point
            )
            hit_collection_cap = elapsed >= self._max_collection_seconds
            if has_minimum_after_collection or hit_collection_cap:
                self._print_point_stats(point, valid_count)
                self.current_index += 1
                self.phase = "stabilize"
                self.phase_started_at = now
                self._draw_current_point()

        self.root.after(16, self._tick)

    def _record_sample(self, gaze: GazeResult, target: tuple[int, int], now: float) -> None:
        self.samples.append(
            CalibrationSample(raw_gaze=(gaze.raw_x, gaze.raw_y), target_screen=target, timestamp=now, confidence=gaze.confidence)
        )
        self.sample_diagnostics.append(
            {
                "target": list(target),
                "t": now,
                "raw": [gaze.raw_x, gaze.raw_y],
                "features": gaze.metadata.get("landmark_features"),
                "eyetrax": gaze.metadata.get("eyetrax_features"),
            }
        )

    def _pursuit_position(self, seconds: float) -> tuple[int, int]:
        """Lissajous path over the screen (x period 9 s, y period 13 s), starting at the centre."""
        margin = self.config.pursuit_margin
        x = 0.5 + (0.5 - margin) * sin(2 * pi * seconds / 9.0)
        y = 0.5 + (0.5 - margin) * sin(2 * pi * seconds / 13.0)
        return round(x * (self.screen_width - 1)), round(y * (self.screen_height - 1))

    def _tick_pursuit(self, now: float) -> None:
        """Smooth-pursuit calibration: hundreds of target positions, so time cannot stand in for position.

        With 9 static dots shown in sequence, a 490-feature model memorised the dots (32 px fit)
        and missed the check points by 760-860 px (2026-10-15).
        """
        elapsed = now - self.phase_started_at
        lead_in = 1.5  # let the eyes lock on before recording
        motion = max(0.0, elapsed - lead_in)
        x, y = self._pursuit_position(motion)
        self.canvas.delete("all")
        self.canvas.create_oval(x - 14, y - 14, x + 14, y + 14, fill="#00d084", outline="white", width=3)
        self.canvas.create_text(
            self.screen_width // 2, self.screen_height - 60,
            text="Follow the moving dot with your eyes. Keep your head still. Esc cancels.",
            fill="white", font=("Segoe UI", 18),
        )
        if motion > 0:
            gaze = self.provider.read_gaze()
            if gaze is not None and self._is_usable_gaze(gaze) and self._eyes_open(gaze):
                # Label with where the dot was a moment ago: pursuing eyes and the pipeline lag behind.
                target = self._pursuit_position(max(0.0, motion - self.config.pursuit_lag_ms / 1000.0))
                self._record_sample(gaze, target, now)
        if motion >= self.config.pursuit_seconds:
            print(f"Pursuit calibration collected {len(self.samples)} samples.")
            self.phase = "stabilize"
            self.phase_started_at = now
            self._draw_current_point()

    @staticmethod
    def _eyes_open(gaze: GazeResult) -> bool:
        features = gaze.metadata.get("landmark_features") or {}
        openness = min(features.get("open_left", 1.0), features.get("open_right", 1.0))
        return openness >= 0.12

    def _draw_current_point(self) -> None:
        self.canvas.delete("all")
        if self.current_index >= len(self.points):
            return
        point = self.points[self.current_index]
        radius = 14
        self.canvas.create_oval(
            point.screen_x - radius,
            point.screen_y - radius,
            point.screen_x + radius,
            point.screen_y + radius,
            fill="#00d084",
            outline="white",
            width=3,
        )
        self.canvas.create_text(
            self.screen_width // 2,
            self.screen_height - 60,
            text=f"Point {self.current_index + 1}/{len(self.points)} - look at the dot. Esc cancels.",
            fill="white",
            font=("Segoe UI", 18),
        )

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._split_holdout_samples()
        # Re-centre keeps the stored model and only refits the affine stage on its predictions.
        fit_model = self.config.gaze_backend == "landmark" and not self.config.recentre
        self.landmark_model = self._fit_landmark_model() if fit_model else None
        raw, targets = self._mapping_training_data()
        mapping_parameters: dict[str, object] = {}
        mapping_success = False
        selected_mapping_model_type = self.config.mapping_model_type
        holdout: tuple[HoldoutEvaluation, dict[str, float | None]] | None = None
        try:
            if self.config.holdout_enabled:
                fitted_mapping, holdout = self._fit_mapping_with_holdout(raw, targets)
            else:
                fitted_mapping = self._fit_mapping(raw, targets)
            selected_mapping_model_type = fitted_mapping.model_type
            mapping_parameters = fitted_mapping.parameters
            mapping_success = True
        except (ValueError, RuntimeError) as exc:
            print(f"Calibration warning: mapping model training failed. {exc}")
        if mapping_success and (self.config.mapping_model_type == "auto" or holdout is not None):
            print(f"Calibration selected mapping model: {selected_mapping_model_type}")

        mapping_diagnostics = {}
        if mapping_success:
            temporary_profile = new_profile(
                screen_width=self.screen_width,
                screen_height=self.screen_height,
                camera_index=self.config.camera_index,
                calibration_points=self.points,
                samples=self.samples,
                mapping_model_type=selected_mapping_model_type,
                mapping_parameters=mapping_parameters,
                gaze_backend=self.config.gaze_backend,
                detector_backend=self.config.detector_backend,
                blink_backend=self.config.blink_backend,
                calibration_point_layout="pursuit" if self.config.pursuit_seconds > 0 else f"{len(self.points)}-point",
                backend_metadata=self.config.backend_metadata,
            )
            mapping_diagnostics = diagnostics_to_metrics(diagnose_profile_mapping(temporary_profile))
        quality = analyze_calibration_quality(
            self.samples,
            expected_point_count=len(self.points),  # 0 for pursuit
            mapping_model_training_success=mapping_success,
            # Pursuit samples each have their own target; per-target counts do not apply.
            min_samples_per_point=1 if self.config.pursuit_seconds > 0 else self.config.min_valid_samples_per_point,
            mapping_diagnostics=mapping_diagnostics,
            in_sample_error_checks=holdout is None,
        )
        if self.config.holdout_enabled and mapping_success:
            quality = self._apply_holdout_quality(quality, holdout)
        face_baseline = summarize_face_baseline(getattr(self.provider, "face_poses", []))
        face_frames = int(getattr(self.provider, "face_frames", 0) or 0)
        edge_ratio = int(getattr(self.provider, "face_edge_frames", 0) or 0) / face_frames if face_frames else 0.0
        if edge_ratio > 0.2:
            quality = replace(
                quality,
                quality=worse_quality(quality.quality, "needs_review"),
                warnings=[
                    *quality.warnings,
                    f"face was partly outside the camera view in {edge_ratio:.0%} of frames; tilt the camera "
                    "or adjust your seat so your whole face, including the chin, is visible, then recalibrate",
                ],
                metrics={**quality.metrics, "face_edge_ratio": edge_ratio},
            )
        if face_baseline is not None:
            warnings = list(quality.warnings)
            if face_baseline["size"] < self.config.min_face_width:
                # Advisory only: one live session at 0.19 frame width was poor; 0.22-0.30 were good.
                warnings.append(
                    f"face is small in the camera image ({face_baseline['size']:.0%} of frame width); "
                    "sit closer to the camera and recalibrate for better accuracy"
                )
            quality = replace(
                quality, warnings=warnings, metrics={**quality.metrics, "face_baseline": face_baseline}
            )
        profile = new_profile(
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            camera_index=self.config.camera_index,
            calibration_points=self.points,
            samples=self.samples,
            mapping_model_type=selected_mapping_model_type,
            mapping_parameters=mapping_parameters,
            gaze_backend=self.config.gaze_backend,
            detector_backend=self.config.detector_backend,
            blink_backend=self.config.blink_backend,
            calibration_point_layout="pursuit" if self.config.pursuit_seconds > 0 else f"{len(self.points)}-point",
            backend_metadata=self.config.backend_metadata,
            sample_count_per_point=quality.sample_count_per_point,
            confidence_statistics=quality.confidence_statistics,
            calibration_quality=quality.quality,
            calibration_warnings=quality.warnings,
            quality_metrics=quality.metrics,
        )
        saved_path, message = self._save_profile(profile, quality.quality)
        if not self.config.recentre:  # keep the pursuit data the model was trained on
            self._save_sample_diagnostics(saved_path)
        if self.landmark_model is not None:
            self.landmark_model.save(landmark_model_path(saved_path))
            if saved_path == Path(self.config.output_path):  # accepted sessions only
                rows = [(d["eyetrax"], tuple(d["target"])) for d in self.sample_diagnostics if d.get("eyetrax")]
                kept = append_history(
                    landmark_history_path(saved_path), [r for r, _t in rows], [t for _r, t in rows]
                )
                print(f"Calibration history now holds {kept} session(s).")
        self._print_quality_report(quality.quality, quality.metrics, quality.confidence_statistics, quality.warnings)
        print(message)
        self.provider.close()
        self.canvas.delete("all")
        self.canvas.create_text(
            self.screen_width // 2,
            self.screen_height // 2,
            text=message,
            fill="white",
            font=("Segoe UI", 24),
        )
        self.root.after(1200, self.root.destroy)

    def _cancel(self) -> None:
        self.provider.close()
        self.root.destroy()

    def _save_profile(self, profile: object, quality: str) -> tuple[Path, str]:
        """Save the profile; unusable candidates never replace the active profile."""
        output_path = Path(self.config.output_path)
        if self.config.protect_active_profile and quality in UNUSABLE_QUALITIES:
            rejected_path = rejected_profile_path(output_path)
            save_calibration_profile(profile, rejected_path)  # type: ignore[arg-type]
            kept = "previous profile kept" if output_path.exists() else "no active profile"
            return rejected_path, (
                f"Calibration quality is {quality}: {kept}. Diagnostic copy saved to {rejected_path}. "
                "Please retry calibration."
            )
        save_calibration_profile(profile, output_path)  # type: ignore[arg-type]
        return output_path, f"Calibration ({quality}) saved to {output_path}"

    def _save_sample_diagnostics(self, profile_path: Path) -> None:
        if not self.sample_diagnostics:
            return
        path = profile_path.with_name(f"{profile_path.stem}.samples.json")
        try:
            path.write_text(json.dumps({"samples": self.sample_diagnostics}), encoding="utf-8")
        except OSError as exc:
            print(f"Calibration warning: could not save sample diagnostics. {exc}")

    def _fit_landmark_model(self) -> LandmarkRidgeModel | None:
        """Fit the landmark ridge model on training targets and replace raw gaze with its output.

        Check-point samples are predicted by a model that never saw them, so the held-out quality
        rating stays honest. Afterwards every sample's raw gaze is the normalized prediction, and
        the usual mapping, domain and quality steps run unchanged.
        """
        features = {d["t"]: d.get("eyetrax") for d in self.sample_diagnostics}
        training = [(s, features.get(s.timestamp)) for s in self.samples]
        training = [(s, f) for s, f in training if f]
        if len(training) < 3:
            print("Calibration warning: too few landmark samples to fit the landmark gaze model.")
            return None
        rows = [f for _s, f in training]
        targets = [s.target_screen for s, _f in training]
        past_x, past_y = load_history(landmark_history_path(Path(self.config.output_path)))
        if len(past_x) and past_x.shape[1] == len(rows[0]):
            print(f"Landmark model also trains on {len(past_x)} frames from earlier calibrations.")
            rows = rows + past_x.tolist()
            targets = targets + [tuple(t) for t in past_y.tolist()]
        model = LandmarkRidgeModel.fit(
            rows,
            targets,
            alpha=self.config.landmark_ridge_alpha,
            screen_width=self.screen_width,
            screen_height=self.screen_height,
        )

        def predicted(samples: list[CalibrationSample]) -> list[CalibrationSample]:
            out = []
            for sample in samples:
                vector = features.get(sample.timestamp)
                if vector:
                    out.append(replace(sample, raw_gaze=model.predict_normalized(vector)))
            return out

        self.samples = predicted(self.samples)
        self.holdout_samples = predicted(self.holdout_samples)
        return model

    def _split_holdout_samples(self) -> None:
        """Keep check-point samples out of training data, diagnostics and the saved profile."""
        holdout_targets = {(p.screen_x, p.screen_y) for p in self.points[self.training_point_count:]}
        self.holdout_samples = [s for s in self.samples if s.target_screen in holdout_targets]
        self.samples = [s for s in self.samples if s.target_screen not in holdout_targets]
        self.points = self.points[: self.training_point_count]

    def _fit_mapping_with_holdout(
        self,
        raw: list[tuple[float, float]],
        targets: list[tuple[float, float]],
    ) -> tuple[_FittedMapping, tuple[HoldoutEvaluation, dict[str, float | None]] | None]:
        requested_type = str(self.config.mapping_model_type).lower()
        candidates = self.config.holdout_candidates if requested_type == "auto" else (requested_type,)
        selection = select_mapping_by_holdout(
            raw,
            targets,
            self.holdout_samples,
            candidates=candidates,
            min_samples_per_point=self.config.min_valid_samples_per_point,
            min_points=self.config.holdout_min_points,
        )
        if selection is None:
            # Too few usable check points: fall back to a conservative fixed mapper, never IDW.
            fallback = candidates[0] if requested_type == "auto" else requested_type
            model = create_mapping_model(fallback)
            model.fit(raw, targets)
            return _FittedMapping(model.model_type.value, model.to_parameters()), None
        model, evaluation, errors = selection
        return _FittedMapping(model.model_type.value, model.to_parameters()), (evaluation, errors)

    def _apply_holdout_quality(
        self,
        quality: CalibrationQualityReport,
        holdout: tuple[HoldoutEvaluation, dict[str, float | None]] | None,
    ) -> CalibrationQualityReport:
        warnings = list(quality.warnings)
        metrics = dict(quality.metrics)
        if holdout is None:
            warnings.append(
                f"fewer than {self.config.holdout_min_points} check points were usable; accuracy is unverified"
            )
            return replace(quality, quality=worse_quality(quality.quality, "needs_review"), warnings=warnings, metrics=metrics)

        evaluation, candidate_errors = holdout
        mean_error = float(evaluation.mean_error_px or 0.0)
        result = holdout_quality(mean_error, self.config.holdout_good_px, self.config.holdout_acceptable_px)
        metrics["holdout"] = {
            "selected_model": evaluation.model_type,
            "mean_error_px": mean_error,
            "max_error_px": evaluation.max_error_px,
            "candidate_mean_error_px": candidate_errors,
            "points": [
                {"target": list(point.target), "samples": point.samples, "error_px": point.error_px}
                for point in evaluation.points
            ],
            "good_px": self.config.holdout_good_px,
            "acceptable_px": self.config.holdout_acceptable_px,
        }
        if result != "good":
            warnings.append(f"check-point mean error is {mean_error:.0f}px ({result})")
        return replace(quality, quality=worse_quality(quality.quality, result), warnings=warnings, metrics=metrics)

    def _is_usable_gaze(self, gaze: GazeResult) -> bool:
        if not isfinite(gaze.raw_x) or not isfinite(gaze.raw_y):
            return False
        if gaze.confidence < self.config.min_confidence:
            return False
        return True

    @staticmethod
    def _print_quality_report(
        quality: str,
        metrics: dict[str, object],
        confidence_statistics: dict[str, float | None],
        warnings: list[str],
    ) -> None:
        print("Calibration quality report")
        print(f"  quality: {quality}")
        print(f"  points collected: {metrics.get('points_with_valid_samples')}/{metrics.get('point_count')}")
        print(f"  total samples: {metrics.get('total_samples')}")
        print(f"  valid samples: {metrics.get('valid_samples')}")
        print(
            "  raw_x min/max/range: "
            f"{metrics.get('raw_x_min')}/{metrics.get('raw_x_max')}/{metrics.get('raw_x_range')}"
        )
        print(
            "  raw_y min/max/range: "
            f"{metrics.get('raw_y_min')}/{metrics.get('raw_y_max')}/{metrics.get('raw_y_range')}"
        )
        print(
            "  confidence min/mean/max: "
            f"{confidence_statistics.get('min')}/{confidence_statistics.get('mean')}/"
            f"{confidence_statistics.get('max')}"
        )
        print(f"  mapping model training success: {metrics.get('mapping_model_training_success')}")
        holdout = metrics.get("holdout")
        if isinstance(holdout, dict):
            candidates = ", ".join(
                f"{name}={'n/a' if error is None else f'{error:.0f}px'}"
                for name, error in dict(holdout.get("candidate_mean_error_px", {})).items()
            )
            print(
                f"  check points: model={holdout.get('selected_model')} "
                f"mean_error={float(holdout.get('mean_error_px') or 0.0):.0f}px "
                f"max_error={float(holdout.get('max_error_px') or 0.0):.0f}px candidates: {candidates}"
            )
        baseline = metrics.get("face_baseline")
        if isinstance(baseline, dict):
            print(
                "  face baseline: "
                f"center=({float(baseline['center_x']):.3f},{float(baseline['center_y']):.3f}) "
                f"width={float(baseline['size']):.3f} samples={int(baseline['samples'])}"
            )
        for warning in warnings:
            print(f"  warning: {warning}")
        if metrics.get("point_statistics"):
            print("  per-point stats:")
            for point in metrics.get("point_statistics", []):
                if not isinstance(point, dict):
                    continue
                print(
                    "    "
                    f"point={point.get('index')} "
                    f"target={point.get('target_screen')} "
                    f"samples={point.get('valid_sample_count')} "
                    f"raw_x_mean={_fmt(point.get('raw_x_mean'))} "
                    f"raw_x_range={_fmt(point.get('raw_x_range'))} "
                    f"raw_y_mean={_fmt(point.get('raw_y_mean'))} "
                    f"raw_y_range={_fmt(point.get('raw_y_range'))} "
                    f"confidence_mean={_fmt(point.get('confidence_mean'))}"
                )

    @property
    def _stabilization_seconds(self) -> float:
        return self.config.stabilization_ms / 1000 if self.config.stabilization_ms else self.config.stabilization_seconds

    @property
    def _collection_seconds(self) -> float:
        return self.config.collection_ms / 1000 if self.config.collection_ms else self.config.sample_seconds

    @property
    def _max_collection_seconds(self) -> float:
        if self.config.max_collection_ms_per_point:
            return self.config.max_collection_ms_per_point / 1000
        return self._collection_seconds

    def _should_sample(self, now: float) -> bool:
        if self.config.sample_interval_ms <= 0:
            return True
        return now - self._last_sample_at >= self.config.sample_interval_ms / 1000

    def _valid_sample_count_for_point(self, point: CalibrationPoint) -> int:
        target = (point.screen_x, point.screen_y)
        return sum(1 for sample in self.samples if sample.target_screen == target)

    def _print_point_stats(self, point: CalibrationPoint, valid_count: int) -> None:
        target = (point.screen_x, point.screen_y)
        point_samples = [sample for sample in self.samples if sample.target_screen == target]
        raw_x_values = [sample.raw_gaze[0] for sample in point_samples]
        raw_y_values = [sample.raw_gaze[1] for sample in point_samples]
        confidence_values = [
            sample.confidence
            for sample in point_samples
            if sample.confidence is not None
        ]
        status = "ok" if valid_count >= self.config.min_valid_samples_per_point else "weak"
        print(
            "Calibration point "
            f"{self.current_index + 1}/{len(self.points)} "
            f"target=({point.screen_x},{point.screen_y}) "
            f"samples={valid_count} "
            f"raw_x_mean={_fmt(_mean_or_none(raw_x_values))} "
            f"raw_x_range={_fmt(_range_or_zero(raw_x_values))} "
            f"raw_y_mean={_fmt(_mean_or_none(raw_y_values))} "
            f"raw_y_range={_fmt(_range_or_zero(raw_y_values))} "
            f"confidence_mean={_fmt(_mean_or_none(confidence_values))} "
            f"status={status}"
        )

    def _mapping_training_data(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if self.config.mapping_fit_strategy == "all_samples":
            return (
                [sample.raw_gaze for sample in self.samples],
                [(float(sample.target_screen[0]), float(sample.target_screen[1])) for sample in self.samples],
            )
        return calibration_point_means(self.samples)

    def _fit_mapping(
        self,
        raw: list[tuple[float, float]],
        targets: list[tuple[float, float]],
    ) -> _FittedMapping:
        requested_type = str(self.config.mapping_model_type).lower()
        if requested_type != "auto":
            model = create_mapping_model(requested_type)
            model.fit(raw, targets)
            return _FittedMapping(model_type=model.model_type.value, parameters=model.to_parameters())

        candidates = ("grid", "idw", "polynomial", "linear", "affine")
        best_score: float | None = None
        best_model_type: str | None = None
        best_parameters: dict[str, object] | None = None
        for candidate in candidates:
            model = create_mapping_model(candidate)
            try:
                model.fit(raw, targets)
            except (ValueError, RuntimeError):
                continue
            score = self._mapping_score(model)
            if best_score is None or score < best_score:
                best_score = score
                best_model_type = model.model_type.value
                best_parameters = model.to_parameters()

        if best_model_type is None or best_parameters is None:
            raise RuntimeError("auto mapping could not fit any candidate model")
        return _FittedMapping(model_type=best_model_type, parameters=best_parameters)

    def _mapping_score(self, model: object) -> float:
        raw_means, targets = calibration_point_means(self.samples)
        if not raw_means:
            return float("inf")
        point_score = self._mean_prediction_error_score(model, raw_means, targets)
        sample_raw = [sample.raw_gaze for sample in self.samples]
        sample_targets = [(float(sample.target_screen[0]), float(sample.target_screen[1])) for sample in self.samples]
        sample_score = self._mean_prediction_error_score(model, sample_raw, sample_targets)
        sample_clipped_ratio = self._prediction_clipped_ratio(model, sample_raw)
        return max(point_score, sample_score) + (sample_clipped_ratio * 4.0)

    def _mean_prediction_error_score(
        self,
        model: object,
        raw_values: list[tuple[float, float]],
        targets: list[tuple[float, float]],
    ) -> float:
        if not raw_values:
            return float("inf")
        total = 0.0
        for raw, target in zip(raw_values, targets):
            prediction = model.predict(raw)  # type: ignore[attr-defined]
            total += abs(prediction.x - target[0]) / max(1, self.screen_width)
            total += abs(prediction.y - target[1]) / max(1, self.screen_height)
        return total / len(raw_values)

    def _prediction_clipped_ratio(
        self,
        model: object,
        raw_values: list[tuple[float, float]],
    ) -> float:
        if not raw_values:
            return 1.0
        clipped_count = 0
        for raw in raw_values:
            prediction = model.predict(raw)  # type: ignore[attr-defined]
            if (
                prediction.x < 0
                or prediction.x > self.screen_width - 1
                or prediction.y < 0
                or prediction.y > self.screen_height - 1
            ):
                clipped_count += 1
        return clipped_count / len(raw_values)


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _range_or_zero(values: list[float]) -> float:
    if not values:
        return 0.0
    return max(values) - min(values)


def _fmt(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, (float, int)):
        return f"{float(value):.3f}"
    return str(value)
