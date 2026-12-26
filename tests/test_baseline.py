"""Unit tests for CosineKNNBaseline and batched top_k_cosine_neighbors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SEED, compute_file_hash
from src.evaluate import EVAL_COLUMNS, evaluate_model
from src.models.base import EXPECTED_PROCESSED_ARTIFACTS, top_k_cosine_neighbors
from src.models.baseline import CosineKNNBaseline, run_baseline_validation


def test_cosine_knn_baseline_contract_and_uniqueness() -> None:
    """CosineKNNBaseline returns None labels, exact k=10 unique non-self Python ints."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(40, 12)).astype(np.float32)

    model = CosineKNNBaseline(batch_size=7)
    with pytest.raises(RuntimeError, match="fitted"):
        model.recommend(np.array([0]))

    fitted = model.fit(X)
    assert fitted is model
    assert model.get_labels() is None

    queries = np.array([0, 5, 19, 39])
    preds = model.recommend(queries, k=10)
    assert set(preds.keys()) == {0, 5, 19, 39}
    for q, recs in preds.items():
        assert isinstance(q, int)
        assert len(recs) == 10
        assert all(isinstance(r, int) for r in recs)
        assert q not in recs
        assert len(set(recs)) == 10


def test_cosine_knn_exact_ordering_and_deterministic_tie_breaking() -> None:
    """Descending cosine similarity with deterministic ascending candidate-index tie-breaks."""
    # Query 0 = [1, 0]. Exact ties for candidates 2, 4, 6 (all [1, 0], sim=1.0),
    # then candidates 1, 3 (all [0, 1], sim=0.0), then candidate 5 ([-1, 0], sim=-1.0).
    X = np.array(
        [
            [1.0, 0.0],   # 0 (query)
            [0.0, 1.0],   # 1 (sim=0.0)
            [2.0, 0.0],   # 2 (sim=1.0)
            [0.0, 3.0],   # 3 (sim=0.0)
            [5.0, 0.0],   # 4 (sim=1.0)
            [-1.0, 0.0],  # 5 (sim=-1.0)
            [0.5, 0.0],   # 6 (sim=1.0)
        ],
        dtype=np.float32,
    )

    model = CosineKNNBaseline().fit(X)
    preds = model.recommend(np.array([0]), k=4)
    # Top 3 tied at 1.0 -> [2, 4, 6]; 4th tied at 0.0 -> smaller index 1 (before 3)
    assert preds[0] == [2, 4, 6, 1]

    # Verify tie-breaking works even when cand_indices are passed in reverse order
    rev_idx = np.array([6, 5, 4, 3, 2, 1, 0], dtype=np.int64)
    rev_preds = top_k_cosine_neighbors(
        X_query=X[[0]],
        X_cand=X[rev_idx],
        cand_indices=rev_idx,
        query_indices=np.array([0]),
        k=4,
    )
    assert rev_preds[0] == [2, 4, 6, 1]


def test_cosine_knn_zero_norm_row_safety() -> None:
    """Zero-norm query or candidate rows produce 0.0 similarity (never NaN) and valid Top-k."""
    X = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: zero-norm query
            [1.0, 0.0, 0.0],  # 1
            [0.0, 0.0, 0.0],  # 2: zero-norm candidate
            [0.0, 1.0, 0.0],  # 3
            [0.0, 0.0, 1.0],  # 4
            [1.0, 1.0, 0.0],  # 5
        ],
        dtype=np.float32,
    )
    model = CosineKNNBaseline().fit(X)
    preds = model.recommend(np.array([0, 1]), k=4)
    # Query 0 has 0.0 similarity with every candidate -> smallest 4 non-self indices
    assert preds[0] == [1, 2, 3, 4]
    # Query 1 ([1,0,0]): 5 has sim=0.707, then 2,3,4 tie at 0.0 (and 0 ties at 0.0)
    assert preds[1][0] == 5
    assert set(preds[1]) == {5, 0, 2, 3}

    # Non-finite values (NaN/Inf) are rejected at fit and top_k_cosine_neighbors boundaries
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CosineKNNBaseline().fit(X_nan)
    with pytest.raises(ValueError, match="finite"):
        top_k_cosine_neighbors(
            X_query=X_nan[[0]],
            X_cand=X,
            cand_indices=np.arange(len(X)),
            query_indices=np.array([0]),
            k=3,
        )

    # Duplicate candidate or query indices are rejected
    with pytest.raises(ValueError, match="cand_indices must not contain duplicates"):
        top_k_cosine_neighbors(
            X_query=X[[0]],
            X_cand=X[[1, 1, 2, 3]],
            cand_indices=np.array([1, 1, 2, 3]),
            query_indices=np.array([0]),
            k=2,
        )
    with pytest.raises(ValueError, match="query_indices must not contain duplicates"):
        model.recommend(np.array([0, 0]), k=3)

    # float64 precision is preserved when supplied
    X64 = X.astype(np.float64)
    m64 = CosineKNNBaseline().fit(X64)
    assert m64._X_norm is not None and m64._X_norm.dtype == np.float64


def test_cosine_knn_exclude_same_artist_and_batch_invariance() -> None:
    """exclude_same_artist=True removes same-artist tracks; batch size does not change results."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(30, 8)).astype(np.float32)
    # Make tracks 1, 2, 3 near-identical clones of query 0 and give them the same artist_id=77
    X[1] = X[0] * 1.01
    X[2] = X[0] * 0.99
    X[3] = X[0] * 1.02
    artist_ids = np.arange(30, dtype=np.int64)
    artist_ids[[0, 1, 2, 3]] = 77

    model_small_batch = CosineKNNBaseline(batch_size=2).fit(X)
    model_large_batch = CosineKNNBaseline(batch_size=256).fit(X)

    queries = np.array([0, 4, 10, 15, 29])
    preds_std_small = model_small_batch.recommend(queries, k=10)
    preds_std_large = model_large_batch.recommend(queries, k=10)
    assert preds_std_small == preds_std_large
    # Same-artist clones should appear at top when exclude_same_artist=False
    assert {1, 2, 3}.issubset(set(preds_std_large[0][:3]))

    preds_excl = model_small_batch.recommend(
        queries, k=10, artist_ids=artist_ids, exclude_same_artist=True
    )
    for q, recs in preds_excl.items():
        assert len(recs) == 10
        assert all(artist_ids[r] != artist_ids[q] for r in recs)
    assert {1, 2, 3}.isdisjoint(set(preds_excl[0]))

    # Missing artist_ids with exclude_same_artist=True raises ValueError
    with pytest.raises(ValueError, match="artist_ids"):
        model_small_batch.recommend(queries, k=10, exclude_same_artist=True)

    # Fewer than k eligible candidates raises ValueError
    all_same_artist = np.full(30, 77, dtype=np.int64)
    with pytest.raises(ValueError, match="Fewer than k="):
        model_small_batch.recommend(
            np.array([0]), k=10, artist_ids=all_same_artist, exclude_same_artist=True
        )


@pytest.mark.parametrize("exclude_same_artist", [False, True])
def test_cosine_knn_batch_invariance_near_ties_rank_10_11(exclude_same_artist: bool) -> None:
    """Near-collinear clones and rank 10-11 near-ties stay identical across all batch sizes."""
    rng = np.random.default_rng(SEED)
    n_tracks = 40
    dim = 16
    X = np.zeros((n_tracks, dim), dtype=np.float32)

    base = rng.normal(size=dim).astype(np.float32)
    base /= np.linalg.norm(base)
    ortho = rng.normal(size=dim).astype(np.float32)
    ortho -= float(np.dot(ortho, base)) * base
    ortho /= np.linalg.norm(ortho)

    X[0] = base
    # Tracks 1..9: strictly closer to query 0 (same artist for track 1 to test exclusion shift)
    for rank_i in range(1, 10):
        theta = 0.02 * rank_i
        X[rank_i] = np.float32(np.cos(theta)) * base + np.float32(np.sin(theta)) * ortho

    # Tracks 10, 11, 12, 13: near-tied around the rank 10-11 boundary (with slight scale variance)
    boundary_theta = 0.30
    boundary_vec = (
        np.float32(np.cos(boundary_theta)) * base
        + np.float32(np.sin(boundary_theta)) * ortho
    )
    X[10] = boundary_vec * np.float32(1.01)
    X[11] = boundary_vec * np.float32(0.99)
    X[12] = boundary_vec * np.float32(1.02)
    X[13] = boundary_vec * np.float32(0.98)

    # Remaining tracks: lower similarity background
    for idx in range(14, n_tracks):
        theta = 0.50 + 0.03 * (idx - 14)
        X[idx] = np.float32(np.cos(theta)) * base + np.float32(np.sin(theta)) * ortho

    artist_ids = np.arange(n_tracks, dtype=np.int64)
    # Force track 1 to share query 0's artist so exclude_same_artist shifts rank 10-11 boundary
    artist_ids[1] = artist_ids[0]
    queries = np.array([0, 3, 10, 15, 25, 39], dtype=np.int64)

    batch_sizes = (1, 2, 3, 5, 7, 256)
    outputs = [
        CosineKNNBaseline(batch_size=bs)
        .fit(X)
        .recommend(
            queries,
            k=10,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )
        for bs in batch_sizes
    ]
    for bs, out in zip(batch_sizes[1:], outputs[1:]):
        assert out == outputs[0], f"Batch invariance violated for batch_size={bs}"
        if exclude_same_artist:
            assert 1 not in out[0]
            assert all(artist_ids[r] != artist_ids[0] for r in out[0])


def test_evaluate_model_with_cosine_knn_baseline() -> None:
    """evaluate_model produces NaN for Internal/External and finite values for RecSys metrics."""
    rng = np.random.default_rng(SEED)
    n_tracks = 120
    genres = ["Rock"] * 60 + ["Electronic"] * 60
    X_std = np.vstack(
        [
            rng.normal(loc=2.0, scale=0.3, size=(60, 16)),
            rng.normal(loc=-2.0, scale=0.3, size=(60, 16)),
        ]
    ).astype(np.float32)
    X_pca = X_std[:, :8].copy()
    artist_ids = np.arange(n_tracks, dtype=np.int64)
    # Give query 0 two same-artist neighbors
    artist_ids[[0, 1, 2]] = 999

    meta = pd.DataFrame(
        {
            "row_idx": np.arange(n_tracks, dtype=np.int32),
            "track_id": np.arange(n_tracks, dtype=np.int64),
            "title": [f"t{i}" for i in range(n_tracks)],
            "artist": [f"a{a}" for a in artist_ids],
            "artist_id": artist_ids,
            "album": [f"alb{i}" for i in range(n_tracks)],
            "listens": np.ones(n_tracks, dtype=np.int64),
            "tempo": np.full(n_tracks, 120.0, dtype=np.float32),
            "genre_top": np.asarray(genres, dtype=object),
            "is_labeled": np.ones(n_tracks, dtype=bool),
            "split": ["validation"] * n_tracks,
        }
    )

    row = evaluate_model(
        model=CosineKNNBaseline(batch_size=16),
        X_fit=X_std,
        X_eval_internal=X_pca,
        X_eval_cosine=X_std,
        tracks_meta=meta,
        query_indices=np.array([0, 10, 70, 90]),
        model_name="cosine_knn",
        family="baseline",
        feature_set="std_full",
        k=10,
        min_genre_support=50,
    )

    assert tuple(row.keys()) == EVAL_COLUMNS
    for col in ("davies_bouldin", "quantization_error", "silhouette", "purity", "rand_index", "ari", "jaccard"):
        assert np.isnan(row[col]), f"Expected NaN for {col}"
    for col in (
        "genre_precision@10",
        "macro_genre_precision@10",
        "artist_excl_genre_p10",
        "same_artist_rate@10",
        "unlabeled_rate@10",
        "mean_cosine_sim@10",
        "coverage@10",
        "fit_time_s",
        "query_ms_per_track",
    ):
        assert np.isfinite(row[col]), f"Expected finite value for {col}"
    assert row["genre_precision@10"] == pytest.approx(1.0)
    assert row["macro_genre_precision@10"] == pytest.approx(1.0)
    assert row["artist_excl_genre_p10"] == pytest.approx(1.0)


def test_run_baseline_validation_writes_locked_csv(tmp_path: Path) -> None:
    """run_baseline_validation verifies manifest and writes 3-space val_baseline.csv."""
    rng = np.random.default_rng(SEED)
    n = 120
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()

    # Make val_queries (100..109, Pop) match Pop vectors (P@10 = 1.0) while
    # test_queries (110..119, Pop) match Rock vectors (P@10 = 0.0) to prove val-only evaluation.
    X_std = np.zeros((n, 12), dtype=np.float32)
    X_std[:60, 0] = 1.0      # Rock training tracks
    X_std[60:110, 1] = 1.0   # Pop training + val_queries (100..109) -> all match Pop
    X_std[110:120, 0] = 1.0  # test_queries (110..119) labeled Pop but placed in Rock cluster
    X_pca = X_std[:, :6].copy()
    X_bi = np.clip(X_std[:, :8], 0.0, 1.0).copy()
    X_echo_std = rng.normal(size=(n, 8)).astype(np.float32)
    X_echo_mm = rng.uniform(0.0, 1.0, size=(n, 8)).astype(np.float32)

    np.save(proc_dir / "X_std_full.npy", X_std, allow_pickle=False)
    np.save(proc_dir / "X_pca.npy", X_pca, allow_pickle=False)
    np.save(proc_dir / "X_bi_minmax.npy", X_bi, allow_pickle=False)
    np.save(proc_dir / "X_echo_std.npy", X_echo_std, allow_pickle=False)
    np.save(proc_dir / "X_echo_minmax.npy", X_echo_mm, allow_pickle=False)
    (proc_dir / "feature_names_bi.json").write_text(
        json.dumps([f"f{i}" for i in range(8)]), encoding="utf-8"
    )

    meta = pd.DataFrame(
        {
            "row_idx": np.arange(n, dtype=np.int32),
            "track_id": np.arange(n, dtype=np.int64),
            "title": [f"t{i}" for i in range(n)],
            "artist": [f"a{i}" for i in range(n)],
            "artist_id": np.arange(n, dtype=np.int64),
            "album": [f"alb{i}" for i in range(n)],
            "listens": np.ones(n, dtype=np.int64),
            "tempo": np.full(n, 120.0, dtype=np.float32),
            "genre_top": np.asarray(["Rock"] * 60 + ["Pop"] * 60, dtype=object),
            "is_labeled": np.ones(n, dtype=bool),
            "split": ["training"] * 100 + ["validation"] * 10 + ["test"] * 10,
        }
    )
    meta.to_parquet(proc_dir / "tracks_meta.parquet", index=False)

    queries = {
        "val_queries": list(range(100, 110)),
        "test_queries": list(range(110, 120)),
        "seed": SEED,
    }
    (proc_dir / "query_indices.json").write_text(json.dumps(queries), encoding="utf-8")

    artifacts_sha256 = {
        name: compute_file_hash(proc_dir / name, algorithm="sha256")
        for name in EXPECTED_PROCESSED_ARTIFACTS
    }
    manifest = {"seed": SEED, "artifacts_sha256": artifacts_sha256}
    (proc_dir / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_csv = tmp_path / "results" / "val_baseline.csv"
    df = run_baseline_validation(processed_dir=proc_dir, out_path=out_csv, batch_size=16)

    assert out_csv.is_file()
    reloaded = pd.read_csv(out_csv)
    assert list(reloaded.columns) == list(EVAL_COLUMNS)
    assert list(reloaded["feature_set"]) == ["std_full", "pca", "bi_minmax"]
    assert list(reloaded["model"]) == ["cosine_knn", "cosine_knn", "cosine_knn"]
    assert list(reloaded["family"]) == ["baseline", "baseline", "baseline"]
    assert len(df) == 3
    # Proves val_queries (P@10=1.0) were evaluated rather than test_queries (P@10=0.0)
    assert np.allclose(reloaded["genre_precision@10"].to_numpy(), 1.0)
