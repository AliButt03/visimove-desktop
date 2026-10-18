"""Landmark gaze backend: per-user ridge regression on EyeTrax-style face-landmark features.

Chosen after controlled live tests (2026-10-14): fitted on a calibration and tested on a
validation run a minute later, this signal averaged 163 px error and 100 px frame noise versus
432 px and 153 px for MobileGaze. It reuses the detector's MediaPipe landmarks, so it needs no
extra model inference and no external repository at runtime.

The model predicts the screen position of the calibration targets. Its output is reported as
normalized raw gaze (prediction / screen size), so the existing mapper, edge reach, live-domain
gate, drift protection and smoothing work unchanged.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from visimove.gaze.base_gaze_model import GazeBackendUnavailable
from visimove.gaze.gaze_output import GazeResult
from visimove.gaze.landmark_features import eyetrax_features

PREPROCESSING_VERSION = "landmark-eyetrax-features-v1"
MODEL_SUFFIX = ".landmark_model.json"


def landmark_model_path(profile_path: str | Path) -> Path:
    path = Path(profile_path)
    return path.with_name(f"{path.stem}{MODEL_SUFFIX}")


@dataclass
class LandmarkRidgeModel:
    """Standardized ridge regression from feature vectors to screen pixels (x, y)."""

    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray  # (features, 2)
    intercept: np.ndarray  # (2,)
    screen_width: int
    screen_height: int
    alpha: float

    @classmethod
    def fit(
        cls,
        features: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
        alpha: float,
        screen_width: int,
        screen_height: int,
    ) -> "LandmarkRidgeModel":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(y) or len(x) < 3:
            raise ValueError("landmark model needs at least 3 feature rows matching the targets")
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-9] = 1.0
        xs = (x - mean) / scale
        intercept = y.mean(axis=0)
        # Ridge on centred data: (X'X + aI)^-1 X'y; the intercept is not penalized.
        gram = xs.T @ xs + alpha * np.eye(xs.shape[1])
        coefficients = np.linalg.solve(gram, xs.T @ (y - intercept))
        return cls(mean, scale, coefficients, intercept, int(screen_width), int(screen_height), float(alpha))

    def predict(self, features: Sequence[Sequence[float]]) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        return ((x - self.mean) / self.scale) @ self.coefficients + self.intercept

    def predict_normalized(self, features: Sequence[float]) -> tuple[float, float]:
        x, y = self.predict([features])[0]
        return float(x / max(self.screen_width - 1, 1)), float(y / max(self.screen_height - 1, 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "preprocessing_version": PREPROCESSING_VERSION,
            "alpha": self.alpha,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LandmarkRidgeModel":
        if data.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise ValueError(
                f"landmark model preprocessing {data.get('preprocessing_version')} != {PREPROCESSING_VERSION}"
            )
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            scale=np.asarray(data["scale"], dtype=np.float64),
            coefficients=np.asarray(data["coefficients"], dtype=np.float64),
            intercept=np.asarray(data["intercept"], dtype=np.float64),
            screen_width=int(data["screen_width"]),
            screen_height=int(data["screen_height"]),
            alpha=float(data["alpha"]),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LandmarkRidgeModel":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _load_calibration_frames(model_path: Path) -> tuple[list[list[float]], list[tuple[float, float]]]:
    """Calibration frames from the `<profile>.samples.json` sidecar written beside the model."""
    sidecar = model_path.with_name(model_path.name.replace(MODEL_SUFFIX, ".samples.json"))
    try:
        samples = json.loads(sidecar.read_text(encoding="utf-8"))["samples"]
    except (OSError, KeyError, ValueError):
        return [], []
    rows = [(s["eyetrax"], tuple(s["target"])) for s in samples if s.get("eyetrax") and s.get("target")]
    return [r for r, _t in rows], [t for _r, t in rows]


class LandmarkGazeAdapter:
    """Gaze backend over detector landmarks.

    Without a model (during calibration) it returns a placeholder raw gaze and the feature vector
    in metadata; calibration fits the model afterwards. With a model it returns the prediction.
    """

    backend_name = "landmark"
    preprocessing_version = PREPROCESSING_VERSION

    def __init__(
        self,
        model: LandmarkRidgeModel | None = None,
        temporal_median_window: int = 5,
        base_features: list[list[float]] | None = None,
        base_targets: list[tuple[float, float]] | None = None,
        max_confirmed: int = 20,
    ) -> None:
        self.model = model
        self.temporal_median_window = max(1, int(temporal_median_window))
        self._history: deque[tuple[float, float]] = deque(maxlen=self.temporal_median_window)
        # Calibration frames plus confirmed selections; refitting on both corrects drift in-session.
        self._base_features = base_features or []
        self._base_targets = base_targets or []
        self._confirmed: deque[tuple[list[list[float]], tuple[float, float]]] = deque(maxlen=max(1, max_confirmed))

    @property
    def can_adapt(self) -> bool:
        return self.model is not None and len(self._base_features) >= 3

    def add_confirmed(self, features: list[list[float]], target: tuple[float, float]) -> bool:
        """Learn from a selection that landed on a known target; returns True when refitted.

        In memory only: the saved calibration is never changed, so a restart resets adaptation.
        """
        if not self.can_adapt or not features:
            return False
        assert self.model is not None
        self._confirmed.append((features, target))
        rows = list(self._base_features)
        targets = list(self._base_targets)
        for frames, point in self._confirmed:
            rows.extend(frames)
            targets.extend([point] * len(frames))
        self.model = LandmarkRidgeModel.fit(
            rows, targets, self.model.alpha, self.model.screen_width, self.model.screen_height
        )
        return True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LandmarkGazeAdapter":
        model_path = config.get("model_path")
        if not model_path:
            raise GazeBackendUnavailable("landmark backend needs a calibrated model; run calibration first")
        path = Path(str(model_path))
        if not path.exists():
            raise GazeBackendUnavailable(f"landmark model not found: {path}. Run calibration first.")
        try:
            model = LandmarkRidgeModel.load(path)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            raise GazeBackendUnavailable(f"landmark model could not be loaded: {exc}") from exc
        base_features, base_targets = _load_calibration_frames(path)
        return cls(
            model=model,
            temporal_median_window=int(config.get("temporal_median_window", 5)),
            base_features=base_features,
            base_targets=base_targets,
            max_confirmed=int(config.get("adaptive_max_selections", 20)),
        )

    def estimate(self, frame: Any, detection: Any) -> GazeResult:
        started = perf_counter()
        landmarks = getattr(detection, "landmarks", None)
        points = landmarks.get("normalized", []) if isinstance(landmarks, dict) else []
        features = eyetrax_features(points) if getattr(detection, "found", False) else None
        if features is None:
            self._history.clear()
            return GazeResult(
                raw_x=0.5,
                raw_y=0.5,
                confidence=0.0,
                inference_time_ms=(perf_counter() - started) * 1000.0,
                metadata={"backend": self.backend_name, "fallback": False, "unavailable_reason": "no face landmarks"},
            )
        metadata: dict[str, Any] = {"backend": self.backend_name, "fallback": False, "eyetrax_features": features}
        if self.model is None:
            raw_x, raw_y = 0.5, 0.5
            metadata["calibration_mode"] = True
        else:
            unfiltered = self.model.predict_normalized(features)
            self._history.append(unfiltered)
            raw_x = float(median(p[0] for p in self._history))
            raw_y = float(median(p[1] for p in self._history))
            metadata["unfiltered_raw_gaze"] = unfiltered
            metadata["raw_median_window"] = self.temporal_median_window
        return GazeResult(
            raw_x=raw_x,
            raw_y=raw_y,
            confidence=0.75,
            inference_time_ms=(perf_counter() - started) * 1000.0,
            metadata=metadata,
        )


HISTORY_SUFFIX = ".history.npz"


def landmark_history_path(profile_path: str | Path) -> Path:
    path = Path(profile_path)
    return path.with_name(f"{path.stem}{HISTORY_SUFFIX}")


def load_history(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Feature rows and screen targets from earlier accepted calibrations (empty if none)."""
    try:
        with np.load(path) as data:
            return data["features"].astype(np.float64), data["targets"].astype(np.float64)
    except (OSError, KeyError, ValueError):
        return np.empty((0, 0)), np.empty((0, 2))


def append_history(
    path: Path, features: list[list[float]], targets: list[tuple[int, int]], max_sessions: int = 5
) -> int:
    """Add one accepted calibration session; keep the newest ``max_sessions``. Returns sessions kept.

    Training on several sessions teaches the model the user's natural posture and lighting
    variation, which a single still-held calibration cannot (see CLAUDE_HANDOFF.md session 16).
    """
    new_x = np.asarray(features, dtype=np.float32)
    new_y = np.asarray(targets, dtype=np.float32)
    try:
        with np.load(path) as data:
            x, y, session = data["features"], data["targets"], data["session"]
        if x.shape[1] != new_x.shape[1]:
            raise ValueError("feature layout changed")
    except (OSError, KeyError, ValueError):
        x, y, session = np.empty((0, new_x.shape[1]), np.float32), np.empty((0, 2), np.float32), np.empty(0, np.int32)
    next_id = int(session.max()) + 1 if len(session) else 0
    x = np.vstack([x, new_x])
    y = np.vstack([y, new_y])
    session = np.concatenate([session, np.full(len(new_x), next_id, np.int32)])
    keep_ids = np.unique(session)[-max_sessions:]
    mask = np.isin(session, keep_ids)
    np.savez_compressed(path, features=x[mask], targets=y[mask], session=session[mask])
    return len(keep_ids)
