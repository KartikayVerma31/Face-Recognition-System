from __future__ import annotations

import numpy as np

from matching import find_best_match
from storage import Identity


def identity(name: str, value: float) -> Identity:
    return Identity(name, np.full(128, value), 12, "2026-01-01T00:00:00+00:00")


def test_best_known_identity_is_returned():
    result = find_best_match(np.full(128, 0.01), [identity("Ada", 0), identity("Grace", 1)], threshold=0.55)
    assert result.name == "Ada"
    assert result.distance is not None and result.distance < 0.55


def test_distant_face_is_unknown_but_reports_distance():
    result = find_best_match(np.full(128, 1), [identity("Ada", 0)], threshold=0.55)
    assert result.name == "Unknown"
    assert result.distance is not None and result.distance > 0.55
