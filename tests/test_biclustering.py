"""Tests for 2-Way Spectral Co-clustering recommender with DM3 centered subspace contrast."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.biclustering import SpectralCoclusteringRecommender


def _make_nonnegative_fixture(
    n_samples: int = 120,
    n_features: int = 20,
    n_blocks: int = 4,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.35, 0.55, size=(n_samples, n_features)).astype(np.float32)
    per_block = n_samples // n_blocks
    feats_per_block = n_features // n_blocks
    for b in range(n_blocks):
        r0, r1 = b * per_block, (b + 1) * per_block
        c0, c1 = b * feats_per_block, (b + 1) * feats_per_block
        X[r0:r1, c0:c1] += rng.uniform(0.35, 0.44, size=(per_block, feats_per_block)).astype(
            np.float32
        )
    artist_ids = np.arange(n_samples) % 15
    query_indices = np.array([0, 15, 30, 60, 90], dtype=np.int64)
    feature_names = [f"feat_{i}" for i in range(n_features)]
    return X, artist_ids, query_indices, feature_names


def test_spectral_coclustering_basic_contract_and_exports() -> None:
    X, artist_ids, query_indices, feature_names = _make_nonnegative_fixture()
    model = SpectralCoclusteringRecommender(n_clusters=6, n_init=10, random_state=42)
    assert model.fit(X) is model

    assert model.row_labels_ is not None and model.row_labels_.shape == (X.shape[0],)
    assert model.column_labels_ is not None and model.column_labels_.shape == (X.shape[1],)
    labels = model.get_labels()
    assert labels is not None and np.array_equal(labels, model.row_labels_)

    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=False)
    assert set(recs.keys()) == {int(q) for q in query_indices}
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list and len(set(rec_list)) == 10

    profile = model.get_bicluster_profile(0, feature_names, top_features=5)
    assert profile["bicluster_idx"] == 0
    assert len(profile["top_features"]) == 5
    assert profile["n_tracks"] == len(profile["member_indices"])


def test_spectral_coclustering_two_sided_centered_weights_capture_low_signatures() -> None:
    """Centered two-sided contrast must weight signature features even when anomalously LOW."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0.65, 0.85, size=(60, 8)).astype(np.float32)
    # Cluster 0 (rows 0..19) is defined by very LOW values on feature 0 (e.g., low energy).
    X[:20, 0] = rng.uniform(0.01, 0.04, size=20).astype(np.float32)
    row_labels = np.array([0] * 20 + [1] * 40, dtype=np.int32)
    col_labels = np.zeros(8, dtype=np.int32)

    model = SpectralCoclusteringRecommender(n_clusters=2, random_state=42)
    model._build_subspace_cache(X, row_labels, col_labels)

    prof = model.get_bicluster_profile(0, [f"f{i}" for i in range(8)], top_features=3)
    assert prof["top_features"][0]["feature"] == "f0"


def test_spectral_coclustering_exclude_same_artist() -> None:
    X, artist_ids, query_indices, _ = _make_nonnegative_fixture()
    model = SpectralCoclusteringRecommender(n_clusters=6, random_state=42).fit(X)
    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list and len(set(rec_list)) == 10
        assert all(artist_ids[r] != artist_ids[q] for r in rec_list)


def test_spectral_coclustering_rejects_negative_input() -> None:
    X, _, _, _ = _make_nonnegative_fixture()
    X[2, 3] = -1e-4
    with pytest.raises(ValueError, match="non-negative"):
        SpectralCoclusteringRecommender(n_clusters=4, random_state=42).fit(X)


def test_spectral_coclustering_handles_zero_row_and_zero_col() -> None:
    X, artist_ids, _, _ = _make_nonnegative_fixture(n_samples=60, n_features=12, n_blocks=3)
    X[0, :] = 0.0
    X[:, 0] = 0.0
    model = SpectralCoclusteringRecommender(n_clusters=4, random_state=42).fit(X)
    recs = model.recommend(np.array([0, 5]), k=10, artist_ids=artist_ids, exclude_same_artist=True)
    assert len(recs[0]) == 10 and 0 not in recs[0]
    assert len(recs[5]) == 10 and 5 not in recs[5]


def test_spectral_empty_and_tiny_cluster_fallback() -> None:
    X, artist_ids, _, feature_names = _make_nonnegative_fixture(
        n_samples=40, n_features=12, n_blocks=2
    )
    model = SpectralCoclusteringRecommender(n_clusters=4, random_state=42)
    row_labels = np.array([0, 0, 0] + [1] * 17 + [2] * 20, dtype=np.int32)
    col_labels = np.arange(12, dtype=np.int32) % 3
    model._build_subspace_cache(X, row_labels, col_labels)

    empty_prof = model.get_bicluster_profile(3, feature_names, top_features=4)
    assert empty_prof["n_tracks"] == 0 and empty_prof["member_indices"] == []

    recs = model.recommend(np.array([0]), k=10, artist_ids=artist_ids, exclude_same_artist=True)
    assert len(recs[0]) == 10 and 0 not in recs[0] and len(set(recs[0])) == 10
    assert all(artist_ids[r] != artist_ids[0] for r in recs[0])


def test_spectral_before_fit_raises() -> None:
    model = SpectralCoclusteringRecommender()
    with pytest.raises(RuntimeError):
        model.get_labels()
    with pytest.raises(RuntimeError):
        model.recommend(np.array([0]))
    with pytest.raises(RuntimeError):
        model.get_bicluster_profile(0, ["f0"])


def test_spectral_echonest8_ablation_and_npz_export(tmp_path) -> None:
    X_echo8, artist_ids, query_indices, _ = _make_nonnegative_fixture(
        n_samples=80, n_features=8, n_blocks=2
    )
    sc = SpectralCoclusteringRecommender(n_clusters=8, random_state=42).fit(X_echo8)
    recs = sc.recommend(query_indices[:3], k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list
    out_npz = tmp_path / "bicluster_export.npz"
    np.savez(
        out_npz,
        coclust_row_labels=sc.row_labels_,
        coclust_col_labels=sc.column_labels_,
    )
    loaded = np.load(out_npz, allow_pickle=False)
    assert loaded["coclust_row_labels"].shape == (80,)
    assert loaded["coclust_col_labels"].shape == (8,)


def test_spectral_recommend_validation_guards_and_insufficient_candidates() -> None:
    X = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    model = SpectralCoclusteringRecommender(n_clusters=2, random_state=42).fit(X)

    assert model.recommend(np.array([], dtype=np.int64), k=3) == {}

    with pytest.raises(ValueError, match="Fewer than k=10"):
        model.recommend(np.array([0]), k=10)
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([-1]), k=3)
    with pytest.raises(ValueError, match="query_indices must be in"):
        model.recommend(np.array([8]), k=3)
    with pytest.raises(ValueError, match="duplicates"):
        model.recommend(np.array([0, 0]), k=1)
    with pytest.raises(ValueError, match="integers"):
        model.recommend(np.array([0.5]), k=1)
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=0)
    with pytest.raises(ValueError, match="positive integer"):
        model.recommend(np.array([0]), k=True)  # type: ignore[arg-type]

    same_artist = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="Fewer than k=1"):
        model.recommend(
            np.array([0]), k=1, artist_ids=same_artist, exclude_same_artist=True
        )
