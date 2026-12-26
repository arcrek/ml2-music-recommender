"""Unit tests for textbook 1-Way Agglomerative Hierarchical Clustering recommender."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.clustering import AgglomerativeRecommender


def test_ahc_recommender_contract_and_artist_exclusion() -> None:
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(4, 10)) * 3.0
    X = np.vstack([c + rng.normal(scale=0.3, size=(25, 10)) for c in centers]).astype(np.float32)
    artists = np.arange(100) % 12
    queries = np.array([0, 25, 50, 75], dtype=np.int64)

    model = AgglomerativeRecommender(n_clusters=4, linkage="ward")
    with pytest.raises(RuntimeError, match="fitted"):
        model.get_labels()

    model.fit(X)
    labels = model.get_labels()
    assert labels is not None and labels.shape == (100,)
    assert len(np.unique(labels)) == 4

    recs = model.recommend(queries, k=10, artist_ids=artists, exclude_same_artist=True)
    assert set(recs.keys()) == {0, 25, 50, 75}
    for q, items in recs.items():
        assert len(items) == 10 and len(set(items)) == 10
        assert q not in items
        assert all(artists[r] != artists[q] for r in items)


def test_ahc_fallback_expands_beyond_small_cluster() -> None:
    rng = np.random.default_rng(7)
    small = np.full((3, 6), 10.0, dtype=np.float32) + rng.normal(scale=0.05, size=(3, 6)).astype(np.float32)
    large = rng.normal(size=(30, 6)).astype(np.float32)
    X = np.vstack([small, large])
    artists = np.arange(33) % 8

    model = AgglomerativeRecommender(n_clusters=2, linkage="ward").fit(X)
    recs = model.recommend(np.array([0], dtype=np.int64), k=10, artist_ids=artists, exclude_same_artist=True)
    assert len(recs[0]) == 10 and 0 not in recs[0]
