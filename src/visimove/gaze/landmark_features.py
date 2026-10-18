"""Iris and head-pose features from MediaPipe Face Landmarker (478 points, iris included).

Used to record per-frame evidence for comparing a calibrated landmark-based gaze signal with
MobileGaze. Iris position is expressed relative to each eye's corners, so it measures
eye-in-head rotation. Head yaw/pitch/roll proxies come from the nose tip and eye corners.
"""

from __future__ import annotations

from math import atan2, hypot
from typing import Sequence

# MediaPipe indices. "Right" is the subject's right eye (image left in an unmirrored frame).
RIGHT_EYE = {"outer": 33, "inner": 133, "upper": 159, "lower": 145, "iris": 468}
LEFT_EYE = {"outer": 263, "inner": 362, "upper": 386, "lower": 374, "iris": 473}
NOSE_TIP = 1
REQUIRED_POINTS = 478

Point = Sequence[float]


def landmark_features(points: Sequence[Point]) -> dict[str, float] | None:
    """Return iris and head-pose features, or None when iris landmarks are unavailable."""
    if len(points) < REQUIRED_POINTS:
        return None
    right = _eye_features(points, RIGHT_EYE)
    left = _eye_features(points, LEFT_EYE)
    if right is None or left is None:
        return None
    right_outer, left_outer = points[RIGHT_EYE["outer"]], points[LEFT_EYE["outer"]]
    mid_x = (right_outer[0] + left_outer[0]) / 2.0
    mid_y = (right_outer[1] + left_outer[1]) / 2.0
    interocular = hypot(left_outer[0] - right_outer[0], left_outer[1] - right_outer[1])
    if interocular <= 1e-6:
        return None
    nose = points[NOSE_TIP]
    return {
        "iris_h_right": right[0],
        "iris_v_right": right[1],
        "open_right": right[2],
        "iris_h_left": left[0],
        "iris_v_left": left[1],
        "open_left": left[2],
        "head_yaw": (nose[0] - mid_x) / interocular,
        "head_pitch": (nose[1] - mid_y) / interocular,
        "head_roll": atan2(left_outer[1] - right_outer[1], left_outer[0] - right_outer[0]),
        "interocular": interocular,
    }


def _eye_features(points: Sequence[Point], eye: dict[str, int]) -> tuple[float, float, float] | None:
    outer, inner = points[eye["outer"]], points[eye["inner"]]
    upper, lower, iris = points[eye["upper"]], points[eye["lower"]], points[eye["iris"]]
    axis_x, axis_y = inner[0] - outer[0], inner[1] - outer[1]
    width_sq = axis_x * axis_x + axis_y * axis_y
    if width_sq <= 1e-12:
        return None
    width = width_sq ** 0.5
    rel_x, rel_y = iris[0] - outer[0], iris[1] - outer[1]
    # Position along the corner axis (0 = outer corner, 1 = inner) and signed offset across it.
    horizontal = (rel_x * axis_x + rel_y * axis_y) / width_sq
    vertical = (rel_x * axis_y - rel_y * axis_x) / width_sq * -1.0
    openness = hypot(upper[0] - lower[0], upper[1] - lower[1]) / width
    return horizontal, vertical, openness


# Port of EyeTrax's feature extraction (ck-zhang/EyeTrax, MIT licence, gaze.py
# GazeEstimator.extract_features): eye-region landmarks in a head-aligned frame scaled by the
# inter-eye distance, plus head yaw/pitch/roll. Used to compare a per-user ridge model with
# MobileGaze on the same recorded sessions.
EYETRAX_LEFT_EYE = (
    107, 66, 105, 63, 70, 55, 65, 52, 53, 46, 468, 469, 470, 471, 472, 133, 33,
    173, 157, 158, 159, 160, 161, 246, 155, 154, 153, 145, 144, 163, 7,
    243, 190, 56, 28, 27, 29, 30, 247, 130, 25, 110, 24, 23, 22, 26, 112,
    244, 189, 221, 222, 223, 224, 225, 113, 226, 31, 228, 229, 230, 231, 232, 233,
    193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 143, 156,
)
EYETRAX_RIGHT_EYE = (
    336, 296, 334, 293, 300, 285, 295, 282, 283, 276, 473, 476, 475, 474, 477, 362, 263,
    398, 384, 385, 386, 387, 388, 466, 382, 381, 380, 374, 373, 390, 249,
    463, 414, 286, 258, 257, 259, 260, 467, 359, 255, 339, 254, 253, 252, 256, 341,
    464, 413, 441, 442, 443, 444, 445, 342, 446, 261, 448, 449, 450, 451, 452, 453,
    417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 372, 383,
)
EYETRAX_MUTUAL = (4, 10, 151, 9, 152, 234, 454, 58, 288)
EYETRAX_SUBSET = EYETRAX_LEFT_EYE + EYETRAX_RIGHT_EYE + EYETRAX_MUTUAL


def eyetrax_features(points: Sequence[Point]) -> list[float] | None:
    """EyeTrax feature vector from (x, y, z) normalized landmarks, or None if unavailable."""
    import numpy as np

    if len(points) < REQUIRED_POINTS or any(len(p) < 3 for p in points[:1]):
        return None
    all_points = np.asarray(points, dtype=np.float64)[:, :3]
    left_corner, right_corner, top_of_head = all_points[33], all_points[263], all_points[10]
    eye_center = (left_corner + right_corner) / 2.0
    shifted = all_points - eye_center
    x_axis = right_corner - left_corner
    x_axis /= np.linalg.norm(x_axis) + 1e-9
    y_approx = top_of_head - eye_center
    y_approx /= np.linalg.norm(y_approx) + 1e-9
    y_axis = y_approx - np.dot(y_approx, x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis) + 1e-9
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis) + 1e-9
    rotation = np.column_stack((x_axis, y_axis, z_axis))
    rotated = (rotation.T @ shifted.T).T
    inter_eye = np.linalg.norm(rotation.T @ (right_corner - eye_center) - rotation.T @ (left_corner - eye_center))
    if inter_eye > 1e-7:
        rotated /= inter_eye
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    pitch = np.arctan2(-rotation[2, 0], np.sqrt(rotation[2, 1] ** 2 + rotation[2, 2] ** 2))
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    vector = np.concatenate([rotated[list(EYETRAX_SUBSET)].flatten(), [yaw, pitch, roll]])
    return [round(float(value), 5) for value in vector]
