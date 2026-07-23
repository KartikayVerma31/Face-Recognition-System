"""Private, local persistence for enrolled face embeddings."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

import config


class StoreError(RuntimeError):
    pass


class DuplicateIdentityError(StoreError):
    pass


@dataclass(frozen=True)
class Identity:
    name: str
    embedding: np.ndarray
    sample_count: int
    created_at: str


def _validate_identity(raw: object) -> Identity:
    if not isinstance(raw, dict):
        raise StoreError("An identity record must be an object.")
    name = raw.get("name")
    embedding = raw.get("embedding")
    sample_count = raw.get("sample_count")
    created_at = raw.get("created_at")
    if not isinstance(name, str) or not name.strip():
        raise StoreError("Identity name is missing or invalid.")
    if not isinstance(embedding, list) or len(embedding) != 128:
        raise StoreError(f"Identity '{name}' does not contain a 128-value embedding.")
    if not isinstance(sample_count, int) or sample_count < 1:
        raise StoreError(f"Identity '{name}' has an invalid sample count.")
    if not isinstance(created_at, str) or not created_at:
        raise StoreError(f"Identity '{name}' has no enrollment timestamp.")
    try:
        vector = np.asarray(embedding, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise StoreError(f"Identity '{name}' has a non-numeric embedding.") from error
    if not np.isfinite(vector).all():
        raise StoreError(f"Identity '{name}' has a non-finite embedding.")
    return Identity(name=name.strip(), embedding=vector, sample_count=sample_count, created_at=created_at)


class IdentityStore:
    def __init__(self, path: Path = config.IDENTITIES_PATH) -> None:
        self.path = Path(path)

    def load(self) -> list[Identity]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StoreError(f"Could not read identity store '{self.path}': {error}") from error
        if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("identities"), list):
            raise StoreError("Identity store has an unsupported or malformed format.")
        identities = [_validate_identity(item) for item in raw["identities"]]
        keys = [identity.name.casefold() for identity in identities]
        if len(keys) != len(set(keys)):
            raise StoreError("Identity store contains duplicate names.")
        return identities

    def save(self, identities: Iterable[Identity]) -> None:
        serialized = {
            "version": 1,
            "identities": [
                {
                    "name": item.name,
                    "embedding": item.embedding.astype(float).tolist(),
                    "sample_count": item.sample_count,
                    "created_at": item.created_at,
                }
                for item in identities
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temporary_path.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary_path, self.path)
        except OSError as error:
            raise StoreError(f"Could not save identity store '{self.path}': {error}") from error

    def enroll(self, name: str, embedding: np.ndarray, sample_count: int, replace: bool = False) -> Identity:
        clean_name = name.strip()
        vector = np.asarray(embedding, dtype=np.float64)
        if not clean_name:
            raise StoreError("Name cannot be empty.")
        if vector.shape != (128,) or not np.isfinite(vector).all():
            raise StoreError("Enrollment embedding must contain 128 finite numeric values.")
        identities = self.load()
        matching_indexes = [i for i, item in enumerate(identities) if item.name.casefold() == clean_name.casefold()]
        if matching_indexes and not replace:
            raise DuplicateIdentityError(f"'{clean_name}' is already enrolled. Use --replace to overwrite it.")
        record = Identity(
            name=clean_name,
            embedding=vector,
            sample_count=sample_count,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        if matching_indexes:
            identities[matching_indexes[0]] = record
        else:
            identities.append(record)
        self.save(identities)
        return record

    def delete(self, name: str) -> Identity:
        """Remove one identity by name and return the removed record."""
        clean_name = name.strip()
        if not clean_name:
            raise StoreError("Name cannot be empty.")
        identities = self.load()
        matching_indexes = [i for i, item in enumerate(identities) if item.name.casefold() == clean_name.casefold()]
        if not matching_indexes:
            raise StoreError(f"No enrolled identity named '{clean_name}' was found.")
        removed = identities.pop(matching_indexes[0])
        self.save(identities)
        return removed
