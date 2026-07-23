"""Pure enrollment validation helpers, kept separate from the camera UI."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

import config
from models import FaceObservation


@dataclass(frozen=True)
class CaptureDecision:
    can_capture: bool
    message: str


def validate_capture(faces: Sequence[FaceObservation]) -> CaptureDecision:
    """State whether the current camera frame can contribute an enrollment sample."""
    if not faces:
        return CaptureDecision(False, "No face detected")
    if len(faces) != 1:
        return CaptureDecision(False, "Show exactly one face")
    face = faces[0]
    if not face.is_large_enough:
        return CaptureDecision(False, "Move closer to the camera")
    if not face.is_sharp_enough:
        return CaptureDecision(False, "Hold still / improve lighting")
    return CaptureDecision(True, "Ready - press SPACE to capture")


def average_embeddings(samples: Sequence[np.ndarray], required: int = config.ENROLLMENT_REQUIRED_SAMPLES) -> np.ndarray:
    """Return a validated averaged 128-dimensional enrollment descriptor."""
    if len(samples) < required:
        raise ValueError(f"At least {required} samples are required; received {len(samples)}.")
    matrix = np.vstack([np.asarray(sample, dtype=np.float64) for sample in samples])
    if matrix.ndim != 2 or matrix.shape[1] != 128 or not np.isfinite(matrix).all():
        raise ValueError("Every enrollment sample must contain 128 finite values.")
    return np.mean(matrix, axis=0)
