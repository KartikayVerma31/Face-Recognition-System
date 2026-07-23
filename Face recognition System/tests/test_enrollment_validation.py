from __future__ import annotations

import numpy as np

from enrollment import average_embeddings, validate_capture
from models import FaceObservation


def face(width: int, height: int, blur: float) -> FaceObservation:
    return FaceObservation(0, 0, width - 1, height - 1, np.zeros(128), width, height, blur)


def test_small_face_is_not_enrollment_quality():
    decision = validate_capture([face(20, 100, 100)])
    assert not decision.can_capture
    assert decision.message == "Move closer to the camera"


def test_blurry_face_is_not_enrollment_quality():
    decision = validate_capture([face(100, 100, 0)])
    assert not decision.can_capture
    assert decision.message == "Hold still / improve lighting"


def test_large_sharp_face_is_enrollment_quality():
    assert validate_capture([face(100, 100, 100)]).can_capture


def test_zero_and_multiple_faces_are_rejected():
    assert validate_capture([]).message == "No face detected"
    assert validate_capture([face(100, 100, 100), face(100, 100, 100)]).message == "Show exactly one face"


def test_successful_capture_embeddings_are_averaged():
    result = average_embeddings([np.zeros(128), np.full(128, 2)], required=2)
    np.testing.assert_allclose(result, np.ones(128))
