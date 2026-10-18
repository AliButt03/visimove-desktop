from visimove.gaze.landmark_features import LEFT_EYE, NOSE_TIP, REQUIRED_POINTS, RIGHT_EYE, landmark_features


def _face(iris_shift: float = 0.0, nose_shift: float = 0.0) -> list[tuple[float, float, float]]:
    points = [(0.5, 0.5, 0.0)] * REQUIRED_POINTS
    points = list(points)
    for eye, outer_x, inner_x in ((RIGHT_EYE, 0.40, 0.46), (LEFT_EYE, 0.60, 0.54)):
        center = (outer_x + inner_x) / 2
        points[eye["outer"]] = (outer_x, 0.40, 0.0)
        points[eye["inner"]] = (inner_x, 0.40, 0.0)
        points[eye["upper"]] = (center, 0.39, 0.0)
        points[eye["lower"]] = (center, 0.41, 0.0)
        points[eye["iris"]] = (center + iris_shift, 0.40, 0.0)
    points[NOSE_TIP] = (0.5 + nose_shift, 0.47, 0.0)
    return points


def test_centered_iris_and_head_give_neutral_features() -> None:
    features = landmark_features(_face())

    assert features is not None
    assert abs(features["iris_h_right"] - 0.5) < 1e-9
    assert abs(features["iris_h_left"] - 0.5) < 1e-9
    assert abs(features["iris_v_right"]) < 1e-9
    assert abs(features["head_yaw"]) < 1e-9
    assert features["open_right"] > 0


def test_iris_and_head_turn_move_features() -> None:
    looking = landmark_features(_face(iris_shift=0.01))
    turned = landmark_features(_face(nose_shift=0.02))

    assert looking is not None and turned is not None
    # Image-right iris shift: toward the inner corner for the right eye, the outer for the left.
    assert looking["iris_h_right"] > 0.5 > looking["iris_h_left"]
    assert turned["head_yaw"] > 0


def test_missing_iris_landmarks_return_none() -> None:
    assert landmark_features([(0.5, 0.5, 0.0)] * 468) is None


def test_eyetrax_features_match_reference_shape_and_are_scale_invariant() -> None:
    from visimove.gaze.landmark_features import EYETRAX_SUBSET, eyetrax_features
    import random

    rng = random.Random(3)
    points = [(rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), rng.uniform(-0.05, 0.05)) for _ in range(REQUIRED_POINTS)]
    points[33], points[263], points[10] = (0.42, 0.45, 0.0), (0.58, 0.45, 0.0), (0.50, 0.25, 0.0)
    features = eyetrax_features(points)
    # Same face, larger in the frame (closer to the camera): features must not change.
    scaled = eyetrax_features([(0.5 + (x - 0.5) * 1.2, 0.5 + (y - 0.5) * 1.2, z * 1.2) for x, y, z in points])

    assert features is not None and scaled is not None
    assert len(features) == len(EYETRAX_SUBSET) * 3 + 3
    assert max(abs(a - b) for a, b in zip(features, scaled)) < 1e-3
    assert eyetrax_features(points[:400]) is None
