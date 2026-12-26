"""Tests for Bi-clustering recommenders (SpectralBiclustering, SpectralCoclustering, NMF)."""

from __future__ import annotations
import numpy as np
import pytest
from src.models.biclustering import (
    NMFSoftBiclusteringRecommender,
    SpectralBiclusteringRecommender,
    SpectralCoclusteringRecommender,
)


def _make_nonnegative_fixture(n_samples: int = 120, n_features: int = 20, n_blocks: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.01, 0.1, size=(n_samples, n_features)).astype(np.float32)
    per_block = n_samples // n_blocks
    feats_per_block = n_features // n_blocks
    for b in range(n_blocks):
        r0, r1 = b * per_block, (b + 1) * per_block
        c0, c1 = b * feats_per_block, (b + 1) * feats_per_block
        X[r0:r1, c0:c1] += rng.uniform(0.5, 0.9, size=(per_block, feats_per_block)).astype(np.float32)
    X[0:5, feats_per_block : 2 * feats_per_block] += 0.6
    artist_ids = np.arange(n_samples) % 15
    query_indices = np.array([0, 15, 30, 60, 90], dtype=np.int64)
    feature_names = [f"feat_{i}" for i in range(n_features)]
    return X, artist_ids, query_indices, feature_names


def test_nmf_basic_contract_and_export_attributes() -> None:
    X, artist_ids, query_indices, feature_names = _make_nonnegative_fixture()
    model = NMFSoftBiclusteringRecommender(n_components=6, alpha_W=0.01, max_iter=300, random_state=42)
    assert model.fit(X) is model
    assert model.W_ is not None and model.W_.shape == (X.shape[0], 6) and model.W_.dtype == np.float32
    assert model.H_ is not None and model.H_.shape == (6, X.shape[1]) and model.H_.dtype == np.float32
    assert np.all(model.W_ >= 0.0) and np.all(model.H_ >= 0.0)
    labels = model.get_labels()
    assert labels is not None and labels.shape == (X.shape[0],)
    assert np.array_equal(labels, np.argmax(model.W_, axis=1).astype(np.int32))
    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=False)
    assert set(recs.keys()) == {int(q) for q in query_indices}
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list and len(set(rec_list)) == 10
    profile = model.get_bicluster_profile(0, feature_names, top_features=5)
    assert profile["bicluster_idx"] == 0 and len(profile["top_features"]) == 5
    assert profile["n_primary_tracks"] == len(profile["member_indices"])


def test_nmf_exclude_same_artist() -> None:
    X, artist_ids, query_indices, _ = _make_nonnegative_fixture()
    model = NMFSoftBiclusteringRecommender(n_components=6, random_state=42).fit(X)
    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list
        assert all(artist_ids[r] != artist_ids[q] for r in rec_list)


def test_nmf_rejects_negative_input() -> None:
    X, _, _, _ = _make_nonnegative_fixture()
    X[3, 4] = -0.01
    with pytest.raises(ValueError, match="non-negative"):
        NMFSoftBiclusteringRecommender(n_components=6, random_state=42).fit(X)


def test_nmf_handles_zero_row_and_zero_col_and_k_gt_min_dim() -> None:
    X, artist_ids, _, _ = _make_nonnegative_fixture(n_samples=40, n_features=6, n_blocks=2)
    X[0, :] = 0.0
    X[:, 0] = 0.0
    model = NMFSoftBiclusteringRecommender(n_components=8, max_iter=200, random_state=42).fit(X)
    assert model.W_ is not None and np.isfinite(model.W_).all()
    assert model.H_ is not None and np.isfinite(model.H_).all()
    recs = model.recommend(np.array([0, 5]), k=10, artist_ids=artist_ids, exclude_same_artist=False)
    assert len(recs[0]) == 10 and 0 not in recs[0]
    assert len(recs[5]) == 10 and 5 not in recs[5]


def test_nmf_before_fit_raises() -> None:
    model = NMFSoftBiclusteringRecommender()
    with pytest.raises(RuntimeError):
        model.get_labels()
    with pytest.raises(RuntimeError):
        model.recommend(np.array([0]))
    with pytest.raises(RuntimeError):
        model.get_bicluster_profile(0, ["f0"])


def test_nmf_echonest8_ablation_and_npz_export(tmp_path) -> None:
    X_echo8, artist_ids, query_indices, _ = _make_nonnegative_fixture(n_samples=80, n_features=8, n_blocks=2)
    model = NMFSoftBiclusteringRecommender(n_components=6, alpha_W=0.01, max_iter=300, random_state=42).fit(X_echo8)
    recs = model.recommend(query_indices[:3], k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list
    out_npz = tmp_path / "bicluster_export.npz"
    np.savez(out_npz, nmf_W=model.W_, nmf_H=model.H_)
    loaded = np.load(out_npz, allow_pickle=False)
    assert loaded["nmf_W"].shape == (80, 6) and loaded["nmf_H"].shape == (6, 8)


@pytest.mark.parametrize(
    "model_factory,expected_n_row",
    [
        (
            lambda: SpectralBiclusteringRecommender(
                n_row_clusters=6, n_col_clusters=4, method="scale", n_init=10, random_state=42
            ),
            6,
        ),
        (
            lambda: SpectralCoclusteringRecommender(
                n_clusters=6, n_init=10, random_state=42
            ),
            6,
        ),
    ],
)
def test_spectral_models_basic_contract_and_exports(model_factory, expected_n_row) -> None:
    X, artist_ids, query_indices, feature_names = _make_nonnegative_fixture()
    model = model_factory()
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
    assert expected_n_row == model._n_row_clusters


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: SpectralBiclusteringRecommender(n_row_clusters=6, n_col_clusters=4, random_state=42),
        lambda: SpectralCoclusteringRecommender(n_clusters=6, random_state=42),
    ],
)
def test_spectral_models_exclude_same_artist(model_factory) -> None:
    X, artist_ids, query_indices, _ = _make_nonnegative_fixture()
    model = model_factory().fit(X)
    recs = model.recommend(query_indices, k=10, artist_ids=artist_ids, exclude_same_artist=True)
    for q, rec_list in recs.items():
        assert len(rec_list) == 10 and q not in rec_list and len(set(rec_list)) == 10
        assert all(artist_ids[r] != artist_ids[q] for r in rec_list)


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: SpectralBiclusteringRecommender(n_row_clusters=4, n_col_clusters=4, random_state=42),
        lambda: SpectralCoclusteringRecommender(n_clusters=4, random_state=42),
    ],
)
def test_spectral_models_reject_negative_input(model_factory) -> None:
    X, _, _, _ = _make_nonnegative_fixture()
    X[2, 3] = -1e-4
    with pytest.raises(ValueError, match="non-negative"):
        model_factory().fit(X)


def test_spectral_biclustering_forbids_log_method() -> None:
    with pytest.raises(ValueError, match="log"):
        SpectralBiclusteringRecommender(method="log")


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: SpectralBiclusteringRecommender(n_row_clusters=4, n_col_clusters=3, random_state=42),
        lambda: SpectralCoclusteringRecommender(n_clusters=4, random_state=42),
    ],
)
def test_spectral_models_handle_zero_row_and_zero_col(model_factory) -> None:
    X, artist_ids, _, _ = _make_nonnegative_fixture(n_samples=60, n_features=12, n_blocks=3)
    X[0, :] = 0.0
    X[:, 0] = 0.0
    model = model_factory().fit(X)
    recs = model.recommend(np.array([0, 5]), k=10, artist_ids=artist_ids, exclude_same_artist=True)
    assert len(recs[0]) == 10 and 0 not in recs[0]
    assert len(recs[5]) == 10 and 5 not in recs[5]


def test_spectral_empty_and_tiny_cluster_fallback() -> None:
    X, artist_ids, _, feature_names = _make_nonnegative_fixture(n_samples=40, n_features=12, n_blocks=2)
    model = SpectralBiclusteringRecommender(n_row_clusters=4, n_col_clusters=3, random_state=42)
    # Manually inject an empty cluster (id=3) and tiny cluster (id=0 with only 3 tracks).
    row_labels = np.array([0, 0, 0] + [1] * 17 + [2] * 20, dtype=np.int32)
    col_labels = np.arange(12, dtype=np.int32) % 3
    model._build_subspace_cache(X, row_labels, col_labels, matched_col_boost=1.0)

    empty_prof = model.get_bicluster_profile(3, feature_names, top_features=4)
    assert empty_prof["n_tracks"] == 0 and empty_prof["member_indices"] == []

    recs = model.recommend(np.array([0]), k=10, artist_ids=artist_ids, exclude_same_artist=True)
    assert len(recs[0]) == 10 and 0 not in recs[0] and len(set(recs[0])) == 10
    assert all(artist_ids[r] != artist_ids[0] for r in recs[0])


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: SpectralBiclusteringRecommender(),
        lambda: SpectralCoclusteringRecommender(),
    ],
)
def test_spectral_before_fit_raises(model_factory) -> None:
    model = model_factory()
    with pytest.raises(RuntimeError):
        model.get_labels()
    with pytest.raises(RuntimeError):
        model.recommend(np.array([0]))
    with pytest.raises(RuntimeError):
        model.get_bicluster_profile(0, ["f0"])


def test_spectral_echonest8_ablation_and_npz_export(tmp_path) -> None:
    X_echo8, artist_ids, query_indices, _ = _make_nonnegative_fixture(n_samples=80, n_features=8, n_blocks=2)
    sb = SpectralBiclusteringRecommender(n_row_clusters=8, n_col_clusters=4, random_state=42).fit(X_echo8)
    sc = SpectralCoclusteringRecommender(n_clusters=8, random_state=42).fit(X_echo8)
    for model in (sb, sc):
        recs = model.recommend(query_indices[:3], k=10, artist_ids=artist_ids, exclude_same_artist=True)
        for q, rec_list in recs.items():
            assert len(rec_list) == 10 and q not in rec_list
    out_npz = tmp_path / "bicluster_export.npz"
    np.savez(
        out_npz,
        biclust_row_labels=sb.row_labels_,
        biclust_col_labels=sb.column_labels_,
    )
    loaded = np.load(out_npz, allow_pickle=False)
    assert loaded["biclust_row_labels"].shape == (80,)
    assert loaded["biclust_col_labels"].shape == (8,)
