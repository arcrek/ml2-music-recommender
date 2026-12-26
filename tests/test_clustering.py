"""Unit tests for 1-Way Agglomerative Hierarchical Clustering (AHC) recommender."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.clustering import (
    AgglomerativeRecommender,
    _recommend_within_cluster,
)


def _make_clustered_fixture(
    n_samples: int = 120,
    n_features: int = 16,
    n_true_clusters: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_true_clusters, n_features)).astype(np.float32) * 3.0
    per_cluster = n_samples // n_true_clusters
    X_parts = [
        centers[c] + rng.normal(scale=0.3, size=(per_cluster, n_features)).astype(np.float32)
        for c in range(n_true_clusters)
    ]
    X = np.vstack(X_parts)
    artist_ids = np.arange(X.shape[0]) % 15
    query_indices = np.array([0, 15, 30, 60, 90], dtype=np.int64)
    return X, artist_ids, query_indices


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: AgglomerativeRecommender(
            n_clusters=6, linkage="ward", metric="euclidean", n_neighbors_conn=10
        ),
        lambda: AgglomerativeRecommender(
            n_clusters=6, linkage="average", metric="cosine", n_neighbors_conn=10
        ),
    ],
)
def test_ahc_models_basic_contract(model_factory) -> None:
    X, artist_ids, query_indices = _make_clustered_fixture()
    model = model_factory()

    fitted = model.fit(X)
    assert fitted is model

    labels = model.get_labels()
    assert labels is not None
    assert labels.shape == (X.shape[0],)

    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=False)
    assert set(recs.keys()) == {int(q) for q in query_indices}
    for q, rec_list in recs.items():
        assert len(rec_list) == 10
        assert q not in rec_list
        assert len(set(rec_list)) == 10


def test_ahc_exclude_same_artist() -> None:
    X, artist_ids, query_indices = _make_clustered_fixture()
    model = AgglomerativeRecommender(
        n_clusters=6, linkage="ward", metric="euclidean", n_neighbors_conn=10
    ).fit(X)

    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10
        assert q not in rec_list
        q_artist = artist_ids[q]
        assert all(artist_ids[r] != q_artist for r in rec_list)


def test_tiny_cluster_fallback_expands_to_nearest_centroids() -> None:
    X = np.eye(20, dtype=np.float32)
    labels = np.array([0, 0, 0] + [1] * 8 + [2] * 9, dtype=np.int32)
    centroids = np.zeros((3, 20), dtype=np.float32)
    centroids[0, :3] = 1.0 / np.sqrt(3.0)
    centroids[1, 3:11] = 1.0 / np.sqrt(8.0)
    centroids[2, 11:] = 1.0 / np.sqrt(9.0)
    artist_ids = np.arange(20)

    recs = _recommend_within_cluster(
        X_norm=X,
        labels=labels,
        centroids=centroids,
        query_indices=np.array([0]),
        k=10,
        artist_ids=artist_ids,
        exclude_same_artist=True,
    )
    assert len(recs[0]) == 10
    assert 0 not in recs[0]
    assert len(set(recs[0])) == 10
    assert set(recs[0][:2]) == {1, 2}


def test_recommend_before_fit_raises() -> None:
    model = AgglomerativeRecommender()
    with pytest.raises(RuntimeError):
        model.get_labels()
    with pytest.raises(RuntimeError):
        model.recommend(np.array([0]))


def test_ahc_recommend_validation_guards_and_insufficient_candidates() -> None:
    X = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    model = AgglomerativeRecommender(n_clusters=2, n_neighbors_conn=3).fit(X)

    # Empty query array returns empty dict.
    assert model.recommend(np.array([], dtype=np.int64), k=3) == {}
    assert model.recommend(np.array([]), k=3) == {}

    # Fewer than k eligible tracks across all clusters must raise ValueError.
    with pytest.raises(ValueError, match="Fewer than k=10"):
        model.recommend(np.array([0]), k=10)

    # Negative / out-of-range / duplicate / non-integer / 2D query_indices must raise ValueError.
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([-1]), k=3)
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([8]), k=3)
    with pytest.raises(ValueError, match="duplicates"):
        model.recommend(np.array([0, 0]), k=1)
    with pytest.raises(ValueError, match="integers"):
        model.recommend(np.array([0.5]), k=1)
    with pytest.raises(ValueError, match="integers"):
        model.recommend(np.array([True]), k=1)
    with pytest.raises(ValueError, match="1D"):
        model.recommend(np.array([[0, 1]]), k=1)

    # Non-positive or boolean k must raise ValueError.
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=0)
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=-2)
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=True)  # type: ignore[arg-type]

    # artist_ids mismatch with exclude_same_artist=True must raise ValueError.
    with pytest.raises(ValueError, match="artist_ids length"):
        model.recommend(
            np.array([0]),
            k=1,
            artist_ids=np.arange(4, dtype=np.int64),
            exclude_same_artist=True,
        )

    # All tracks sharing the same artist with exclude_same_artist=True must raise ValueError.
    same_artist = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="Fewer than k=1"):
        model.recommend(
            np.array([0]), k=1, artist_ids=same_artist, exclude_same_artist=True
        )
