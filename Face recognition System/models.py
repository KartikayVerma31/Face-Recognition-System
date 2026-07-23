"""Dlib model loading and per-frame face embedding extraction."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import cv2
import dlib
import numpy as np

import config


class ModelFilesMissingError(RuntimeError):
    """Raised when the two dlib model files have not been downloaded."""


@dataclass(frozen=True)
class FaceObservation:
    """A detected face, using coordinates in the input frame."""

    left: int
    top: int
    right: int
    bottom: int
    embedding: np.ndarray
    width: int
    height: int
    blur_variance: float

    @property
    def is_large_enough(self) -> bool:
        return min(self.width, self.height) >= config.MIN_FACE_SIZE_PX

    @property
    def is_sharp_enough(self) -> bool:
        return self.blur_variance >= config.MIN_BLUR_VARIANCE

    @property
    def is_enrollment_quality(self) -> bool:
        return self.is_large_enough and self.is_sharp_enough


class FaceEngine:
    def __init__(
        self,
        predictor_path: Path = config.PREDICTOR_PATH,
        embedding_model_path: Path = config.EMBEDDING_MODEL_PATH,
        detector: object | None = None,
        shape_predictor: object | None = None,
        recognition_model: object | None = None,
    ) -> None:
        if detector is None or shape_predictor is None or recognition_model is None:
            missing = [str(path) for path in (predictor_path, embedding_model_path) if not path.is_file()]
            if missing:
                joined = "\n  ".join(missing)
                raise ModelFilesMissingError(
                    "Required dlib model files are missing:\n  "
                    f"{joined}\nRun: python scripts/download_models.py"
                )

        self.detector = detector if detector is not None else dlib.get_frontal_face_detector()
        self.shape_predictor = (
            shape_predictor if shape_predictor is not None else dlib.shape_predictor(str(predictor_path))
        )
        self.recognition_model = (
            recognition_model
            if recognition_model is not None
            else dlib.face_recognition_model_v1(str(embedding_model_path))
        )

    def observe(self, frame_bgr: np.ndarray) -> list[FaceObservation]:
        """Detect, align, and encode all faces in a BGR OpenCV frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        observations: list[FaceObservation] = []
        for rect in self.detector(rgb, config.DETECTOR_UPSAMPLE):
            left = max(0, rect.left())
            top = max(0, rect.top())
            right = min(width - 1, rect.right())
            bottom = min(height - 1, rect.bottom())
            if right <= left or bottom <= top:
                continue

            try:
                shape = self.shape_predictor(rgb, rect)
                descriptor = self.recognition_model.compute_face_descriptor(rgb, shape)
            except RuntimeError:
                # A malformed/partial detection should not end the camera session.
                continue

            face_gray = gray[top : bottom + 1, left : right + 1]
            blur = float(cv2.Laplacian(face_gray, cv2.CV_64F).var()) if face_gray.size else 0.0
            observations.append(
                FaceObservation(
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    embedding=np.asarray(descriptor, dtype=np.float64),
                    width=right - left + 1,
                    height=bottom - top + 1,
                    blur_variance=blur,
                )
            )
        return observations


def open_camera(camera_index: int = config.CAMERA_INDEX) -> cv2.VideoCapture:
    """Open the requested camera and fail with a useful setup message."""
    # DirectShow generally gives Windows webcams a smoother native preview than MSMF.
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(camera_index, backend)
    if not camera.isOpened() and backend != cv2.CAP_ANY:
        camera.release()
        camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {camera_index}. Check the camera connection, permissions, "
            "or set CAMERA_INDEX in config.py."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.CAMERA_FOURCC))
    return camera


def resize_for_processing(frame: np.ndarray) -> np.ndarray:
    if config.FRAME_SCALE == 1:
        return frame
    return cv2.resize(frame, None, fx=config.FRAME_SCALE, fy=config.FRAME_SCALE, interpolation=cv2.INTER_AREA)
