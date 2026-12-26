"""Unit tests for CosineKNNBaseline and exact float64 Cosine neighbor search."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import SEED
from src.models.base import l2_normalize_rows, top_k_cosine_from_normalized
from src.models.baseline import CosineKNNBaseline


def test_cosine_knn_contract_and_artist_exclusion() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(50, 12)).astype(np.float32)
    artists = np.arange(50) % 7
    queries = np.array([0, 7, 15], dtype=np.int64)

    model = CosineKNNBaseline(batch_size=4)
    with pytest.raises(RuntimeError, match="fitted"):
        model.recommend(queries)

    model.fit(X)
    assert model.get_labels() is None

    recs = model.recommend(queries, k=10, artist_ids=artists, exclude_same_artist=True)
    assert set(recs.keys()) == {0, 7, 15}
    for q, items in recs.items():
        assert len(items) == 10 and len(set(items)) == 10
        assert q not in items
        assert all(artists[r] != artists[q] for r in items)


def test_top_k_cosine_batch_invariance_and_zero_vector_safety() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(60, 10))
    X[0] = 0.0
    X_norm = l2_normalize_rows(X)
    assert np.isfinite(X_norm).all()

    all_idx = np.arange(60, dtype=np.int64)
    q_idx = np.array([0, 5, 19, 42], dtype=np.int64)
    r_small = top_k_cosine_from_normalized(X_norm[q_idx], X_norm, all_idx, q_idx, k=10, batch_size=2)
    r_large = top_k_cosine_from_normalized(X_norm[q_idx], X_norm, all_idx, q_idx, k=10, batch_size=64)
    assert r_small == r_large
