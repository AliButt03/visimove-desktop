from __future__ import annotations

from visimove.calibration.head_drift import FacePose, face_pose_from_box, face_touches_frame_edge
from visimove.camera.webcam import WebcamCamera
from visimove.gaze.landmark_features import eyetrax_features, landmark_features
from visimove.detection.base_detector import BaseDetector
from visimove.gaze.gaze_output import GazeResult
from visimove.gaze.mobilegaze_adapter import MobileGazeAdapter


class MobileGazeCalibrationGazeProvider:
    """Reads webcam frames and returns real MobileGaze ONNX estimates for calibration.

    The camera must be configured exactly like the runtime camera (same requested mode and
    resize). An unconfigured capture opened at the driver default (640x480, 4:3) while tracking
    used 1280x720 (16:9), so calibration and tracking saw differently framed images.
    """

    def __init__(self, adapter: MobileGazeAdapter, detector: BaseDetector, camera: WebcamCamera) -> None:
        self.adapter = adapter
        self.detector = detector
        self.camera = camera
        # Face positions while gaze samples were collected; the median becomes the drift baseline.
        self.face_poses: list[FacePose] = []
        self.face_frames = 0
        self.face_edge_frames = 0
        self.camera.open()

    def read_gaze(self) -> GazeResult | None:
        webcam_frame = self.camera.read()
        if webcam_frame is None:
            return None
        frame = webcam_frame.frame
        detection = self.detector.detect(frame)
        if not detection.found:
            return None
        gaze = self.adapter.estimate(frame, detection)
        if gaze.confidence <= 0.0:
            return None
        height, width = frame.shape[:2]
        pose = face_pose_from_box(detection.face_box, width, height)
        if pose is not None:
            self.face_poses.append(pose)
        self.face_frames += 1
        if face_touches_frame_edge(detection.face_box, width, height):
            self.face_edge_frames += 1
        landmarks = getattr(detection, "landmarks", None)
        normalized = landmarks.get("normalized", []) if isinstance(landmarks, dict) else []
        gaze.metadata["landmark_features"] = landmark_features(normalized)
        gaze.metadata["eyetrax_features"] = eyetrax_features(normalized)
        return gaze

    def close(self) -> None:
        self.camera.close()
