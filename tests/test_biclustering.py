"""Unit tests for 2-Way Spectral Co-clustering recommender (DM2 - DM3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.biclustering import SpectralCoclusteringRecommender


def _make_block_fixture(n_samples: int = 120, n_features: int = 16, n_blocks: int = 4) -> np.ndarray:
    rng = np.random.default_rng(42)
    X = rng.uniform(0.25, 0.45, size=(n_samples, n_features)).astype(np.float32)
    rs, cs = n_samples // n_blocks, n_features // n_blocks
    for b in range(n_blocks):
        X[b * rs : (b + 1) * rs, b * cs : (b + 1) * cs] += 0.45
    return X


def test_spectral_coclustering_contract_and_profiles() -> None:
    X = _make_block_fixture()
    artists = np.arange(len(X)) % 15
    queries = np.array([0, 30, 60, 90], dtype=np.int64)
    feat_names = [f"feat_{i}" for i in range(X.shape[1])]

    model = SpectralCoclusteringRecommender(n_clusters=4, n_init=10, random_state=42)
    with pytest.raises(RuntimeError, match="fitted"):
        model.get_labels()

    model.fit(X)
    labels = model.get_labels()
    assert labels is not None and labels.shape == (120,)
    assert model.column_labels_ is not None and model.column_labels_.shape == (16,)

    recs = model.recommend(queries, k=10, artist_ids=artists, exclude_same_artist=True)
    for q, items in recs.items():
        assert len(items) == 10 and len(set(items)) == 10
        assert q not in items
        assert all(artists[r] != artists[q] for r in items)

    profile = model.get_bicluster_profile(0, feat_names, top_features=5)
    assert profile["bicluster_idx"] == 0 and len(profile["top_features"]) == 5
    assert "mean_z" in profile["top_features"][0]


def test_spectral_coclustering_rejects_negative_and_handles_zero_rows() -> None:
    X = _make_block_fixture()
    X_neg = X.copy()
    X_neg[0, 0] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        SpectralCoclusteringRecommender(n_clusters=4).fit(X_neg)

    X_zero = X.copy()
    X_zero[0, :] = 0.0
    model = SpectralCoclusteringRecommender(n_clusters=4, random_state=42).fit(X_zero)
    recs = model.recommend(np.array([0], dtype=np.int64), k=10)
    assert len(recs[0]) == 10
