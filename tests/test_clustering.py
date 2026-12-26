"""Unit tests for 1-Way Clustering recommenders (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.clustering import (
    AgglomerativeRecommender,
    KMeansRecommender,
    MiniBatchKMeansRecommender,
    _recommend_within_cluster,
    select_best_pareto,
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
        lambda: KMeansRecommender(n_clusters=6, n_init=10, normalize_l2=True, random_state=42),
        lambda: MiniBatchKMeansRecommender(
            n_clusters=6, batch_size=32, n_init=10, normalize_l2=True, random_state=42
        ),
        lambda: AgglomerativeRecommender(
            n_clusters=6, linkage="ward", metric="euclidean", n_neighbors_conn=10
        ),
        lambda: AgglomerativeRecommender(
            n_clusters=6, linkage="average", metric="cosine", n_neighbors_conn=10
        ),
    ],
)
def test_clustering_models_basic_contract(model_factory) -> None:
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


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: KMeansRecommender(n_clusters=6, n_init=10, random_state=42),
        lambda: MiniBatchKMeansRecommender(n_clusters=6, batch_size=32, n_init=10, random_state=42),
        lambda: AgglomerativeRecommender(n_clusters=6, linkage="ward", metric="euclidean", n_neighbors_conn=10),
    ],
)
def test_exclude_same_artist(model_factory) -> None:
    X, artist_ids, query_indices = _make_clustered_fixture()
    model = model_factory().fit(X)

    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10
        assert q not in rec_list
        q_artist = artist_ids[q]
        assert all(artist_ids[r] != q_artist for r in rec_list)


def test_tiny_cluster_fallback_expands_to_nearest_centroids() -> None:
    # Cluster 0 has only 3 tracks (query 0 + 2 neighbors), cluster 1 & 2 hold the rest.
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
    # Tracks 1 and 2 from cluster 0 must appear before fallback tracks
    assert set(recs[0][:2]) == {1, 2}


def test_recommend_before_fit_raises() -> None:
    model = KMeansRecommender()
    with pytest.raises(RuntimeError):
        model.get_labels()
    with pytest.raises(RuntimeError):
        model.recommend(np.array([0]))


def test_recommend_validation_guards_issue_8() -> None:
    X = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    model = KMeansRecommender(n_clusters=2, n_init=10, random_state=42).fit(X)

    # Fewer than k eligible tracks across all clusters must raise ValueError.
    with pytest.raises(ValueError, match="Fewer than k=10"):
        model.recommend(np.array([0]), k=10)

    # Negative / out-of-range / duplicate query indices must raise ValueError.
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([-1]), k=3)
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([8]), k=3)
    with pytest.raises(ValueError, match="duplicates"):
        model.recommend(np.array([0, 0]), k=1)

    # Non-positive k must raise ValueError.
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=0)
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=-2)

    # All tracks sharing the same artist with exclude_same_artist=True must raise ValueError.
    same_artist = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="Fewer than k=1"):
        model.recommend(np.array([0]), k=1, artist_ids=same_artist, exclude_same_artist=True)


def test_select_best_pareto_issue_10() -> None:
    import pandas as pd

    baseline_ms = {"std_full": 0.40}

    # Case 1: Empty valid set (all > 0.10 ms or coverage < 0.30) must raise ValueError.
    invalid_df = pd.DataFrame(
        [
            {
                "model": "kmeans",
                "feature_set": "std_full",
                "n_clusters": 8,
                "query_ms_per_track": 0.15,
                "coverage@10": 0.35,
                "artist_excl_genre_p10": 0.50,
                "genre_precision@10": 0.55,
            },
            {
                "model": "kmeans",
                "feature_set": "std_full",
                "n_clusters": 16,
                "query_ms_per_track": 0.05,
                "coverage@10": 0.25,
                "artist_excl_genre_p10": 0.52,
                "genre_precision@10": 0.56,
            },
        ]
    )
    with pytest.raises(ValueError, match="No Pareto-valid configuration.*kmeans"):
        select_best_pareto(invalid_df, ["kmeans"], baseline_ms)

    # Case 2: Valid rows exist -> pick highest artist_excl_genre_p10 inside Pareto bounds.
    valid_df = pd.concat(
        [
            invalid_df,
            pd.DataFrame(
                [
                    {
                        "model": "kmeans",
                        "feature_set": "std_full",
                        "n_clusters": 24,
                        "query_ms_per_track": 0.08,
                        "coverage@10": 0.35,
                        "artist_excl_genre_p10": 0.48,
                        "genre_precision@10": 0.52,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    best = select_best_pareto(valid_df, ["kmeans"], baseline_ms)
    assert int(best["n_clusters"]) == 24
    assert float(best["query_ms_per_track"]) <= 0.10
    assert float(best["coverage@10"]) >= 0.30
