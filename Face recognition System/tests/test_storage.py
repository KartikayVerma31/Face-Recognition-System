from __future__ import annotations

import json

import numpy as np
import pytest

from storage import DuplicateIdentityError, IdentityStore, StoreError


def vector(value: float = 0.0) -> np.ndarray:
    return np.full(128, value, dtype=np.float64)


def test_save_and_load_identity(tmp_path):
    store = IdentityStore(tmp_path / "identities.json")
    saved = store.enroll("Ada", vector(0.25), sample_count=12)

    loaded = store.load()

    assert loaded[0].name == "Ada"
    assert loaded[0].sample_count == 12
    np.testing.assert_allclose(loaded[0].embedding, saved.embedding)


def test_duplicate_requires_replace(tmp_path):
    store = IdentityStore(tmp_path / "identities.json")
    store.enroll("Ada", vector(), 12)

    with pytest.raises(DuplicateIdentityError):
        store.enroll("ada", vector(1), 12)

    store.enroll("ada", vector(1), 8, replace=True)
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].name == "ada"
    np.testing.assert_allclose(loaded[0].embedding, vector(1))


def test_malformed_record_is_rejected(tmp_path):
    path = tmp_path / "identities.json"
    path.write_text(json.dumps({"version": 1, "identities": [{"name": "Ada", "embedding": [0], "sample_count": 1, "created_at": "now"}]}))

    with pytest.raises(StoreError, match="128-value"):
        IdentityStore(path).load()


def test_delete_removes_only_requested_identity(tmp_path):
    store = IdentityStore(tmp_path / "identities.json")
    store.enroll("Ada", vector(0), 12)
    store.enroll("Grace", vector(1), 12)

    deleted = store.delete("ada")

    assert deleted.name == "Ada"
    assert [identity.name for identity in store.load()] == ["Grace"]


def test_delete_missing_identity_is_rejected(tmp_path):
    with pytest.raises(StoreError, match="No enrolled identity"):
        IdentityStore(tmp_path / "identities.json").delete("Unknown")
