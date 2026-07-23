"""NumPy distance matching for dlib face embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
from storage import Identity


@dataclass(frozen=True)
class MatchResult:
    identity: Identity | None
    distance: float | None

    @property
    def name(self) -> str:
        return self.identity.name if self.identity is not None else "Unknown"


def find_best_match(
    embedding: np.ndarray, identities: Sequence[Identity], threshold: float = config.MATCH_THRESHOLD
) -> MatchResult:
    if not identities:
        return MatchResult(identity=None, distance=None)
    candidate = np.asarray(embedding, dtype=np.float64)
    if candidate.shape != (128,) or not np.isfinite(candidate).all():
        raise ValueError("Candidate embedding must contain 128 finite values.")
    matrix = np.vstack([identity.embedding for identity in identities])
    distances = np.linalg.norm(matrix - candidate, axis=1)
    best_index = int(np.argmin(distances))
    best_distance = float(distances[best_index])
    if best_distance > threshold:
        return MatchResult(identity=None, distance=best_distance)
    return MatchResult(identity=identities[best_index], distance=best_distance)
