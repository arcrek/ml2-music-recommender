"""Tests for NMFSoftBiclusteringRecommender."""

from __future__ import annotations
import numpy as np
import pytest
from src.models.biclustering import NMFSoftBiclusteringRecommender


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
