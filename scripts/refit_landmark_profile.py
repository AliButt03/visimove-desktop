"""Rebuild the active landmark gaze model from saved calibration data, without recalibrating.

Use after changing `landmark.ridge_alpha` or to fold the calibration history into the model.
Keeps the face baseline and camera metadata; recomputes the model, the affine stage, the raw
domain and the check-point quality from the saved per-sample features.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visimove.calibration import load_calibration_profile
from visimove.calibration.calibration_store import CalibrationSample, save_calibration_profile
from visimove.calibration.holdout import generate_holdout_points, holdout_quality, select_mapping_by_holdout
from visimove.calibration.mapping_diagnostics import calibration_point_means
from visimove.config import load_config
from visimove.gaze.landmark_gaze import (
    LandmarkRidgeModel,
    append_history,
    landmark_history_path,
    landmark_model_path,
    load_history,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the landmark gaze model without recalibrating.")
    parser.add_argument("--profile", default="data/calibration/user_profile_landmark.json")
    args = parser.parse_args()

    config = load_config(PROJECT_ROOT / "config/default.yaml", PROJECT_ROOT / "config/calibration.yaml")
    alpha = float(config.get("landmark", {}).get("ridge_alpha", 100.0))
    calibration = config.get("calibration", {})
    profile_path = PROJECT_ROOT / args.profile
    profile = load_calibration_profile(profile_path)
    samples = json.loads(profile_path.with_name(f"{profile_path.stem}.samples.json").read_text(encoding="utf-8"))["samples"]
    samples = [s for s in samples if s.get("eyetrax")]

    check = {(p.screen_x, p.screen_y) for p in generate_holdout_points(profile.screen_width, profile.screen_height, 0)}
    train = [s for s in samples if tuple(s["target"]) not in check]
    held = [s for s in samples if tuple(s["target"]) in check]
    history = landmark_history_path(profile_path)
    past_x, past_y = load_history(history)
    rows = [s["eyetrax"] for s in train] + past_x.tolist()
    targets = [tuple(s["target"]) for s in train] + [tuple(t) for t in past_y.tolist()]
    model = LandmarkRidgeModel.fit(rows, targets, alpha, profile.screen_width, profile.screen_height)

    def as_samples(rows_: list[dict]) -> list[CalibrationSample]:
        return [
            CalibrationSample(model.predict_normalized(s["eyetrax"]), tuple(s["target"]), float(s["t"]), 0.75)
            for s in rows_
        ]

    train_samples, held_samples = as_samples(train), as_samples(held)
    raw, point_targets = calibration_point_means(train_samples)
    selection = select_mapping_by_holdout(
        raw, [(float(t[0]), float(t[1])) for t in point_targets], held_samples, ["affine"], min_samples_per_point=15, min_points=3
    )
    if selection is None:
        raise SystemExit("Too few check-point samples to rate the refitted model; recalibrate instead.")
    mapping, evaluation, _errors = selection
    mean_error = float(evaluation.mean_error_px or 0.0)
    quality = holdout_quality(mean_error, float(calibration.get("holdout_good_px", 200)), float(calibration.get("holdout_acceptable_px", 300)))
    if quality == "poor":
        raise SystemExit(f"Refitted model is poor on check points ({mean_error:.0f}px); active profile left unchanged.")

    xs = [s.raw_gaze[0] for s in train_samples]
    ys = [s.raw_gaze[1] for s in train_samples]
    metrics = dict(profile.quality_metrics or {})
    metrics["holdout"] = {**metrics.get("holdout", {}), "mean_error_px": mean_error, "max_error_px": evaluation.max_error_px, "refit_alpha": alpha}
    profile = replace(
        profile,
        raw_gaze_samples=train_samples,
        mapping_model_type=mapping.model_type.value,
        mapping_parameters=mapping.to_parameters(),
        raw_x_min=min(xs), raw_x_max=max(xs), raw_y_min=min(ys), raw_y_max=max(ys),
        raw_x_range=max(xs) - min(xs), raw_y_range=max(ys) - min(ys),
        calibration_quality=quality,
        quality_metrics=metrics,
    )
    save_calibration_profile(profile, profile_path)
    model.save(landmark_model_path(profile_path))
    print(f"Refitted alpha={alpha:g} on {len(rows)} frames ({len(past_x)} from history): check points {mean_error:.0f}px -> {quality}")
    if not len(past_x):
        kept = append_history(history, [s["eyetrax"] for s in samples], [tuple(s["target"]) for s in samples])
        print(f"Seeded calibration history with this session ({kept} session).")


if __name__ == "__main__":
    main()
