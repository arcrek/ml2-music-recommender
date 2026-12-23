"""Unit tests for 3-layer evaluation harness, best-config I/O, and manifest verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SEED, compute_file_hash
from src.evaluate import (
    EVAL_COLUMNS,
    _compute_external_metrics,
    _compute_internal_metrics,
    evaluate_model,
    evaluate_predictions,
    load_best_config,
    save_best_config,
)
from src.models.base import (
    EXPECTED_PROCESSED_ARTIFACTS,
    BaseRecommender,
    verify_data_manifest,
)


def _make_tracks_meta(
    genres: list[str | None],
    artist_ids: list[int] | None = None,
) -> pd.DataFrame:
    n = len(genres)
    if artist_ids is None:
        artist_ids = list(range(n))
    return pd.DataFrame(
        {
            "row_idx": np.arange(n, dtype=np.int32),
            "track_id": np.arange(1000, 1000 + n, dtype=np.int64),
            "title": [f"t{i}" for i in range(n)],
            "artist": [f"a{aid}" for aid in artist_ids],
            "artist_id": np.asarray(artist_ids, dtype=np.int64),
            "album": [f"alb{i}" for i in range(n)],
            "listens": np.ones(n, dtype=np.int64),
            "tempo": np.full(n, 120.0, dtype=np.float32),
            "genre_top": np.asarray(genres, dtype=object),
            "is_labeled": np.asarray([g is not None for g in genres], dtype=bool),
            "split": ["training"] * n,
        }
    )


def test_external_metrics_match_prof_doan_worked_example() -> None:
    """Verify Purity, Rand Index, Jaccard, and ARI against DM3 Slides 48-50."""
    y_true = ["1", "1", "1", "1", "2", "2", "2", "2", "2", "2"]
    y_pred = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    meta = _make_tracks_meta(y_true)

    metrics = _compute_external_metrics(meta, y_pred)
    assert metrics["purity"] == pytest.approx(0.9)
    assert metrics["rand_index"] == pytest.approx(32 / 45)
    assert metrics["jaccard"] == pytest.approx(10 / 23)
    assert metrics["ari"] == pytest.approx(adjusted_rand_score(y_true, y_pred))


def test_external_metrics_ignore_unlabeled_tracks() -> None:
    """External metrics must evaluate strictly on tracks with is_labeled == True."""
    y_true: list[str | None] = ["1", "1", "1", "1", "2", "2", "2", "2", "2", "2", None, None]
    y_pred = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 99, 99])
    meta = _make_tracks_meta(y_true)

    metrics = _compute_external_metrics(meta, y_pred)
    assert metrics["purity"] == pytest.approx(0.9)
    assert metrics["rand_index"] == pytest.approx(32 / 45)
    assert metrics["jaccard"] == pytest.approx(10 / 23)


def test_internal_metrics_exact_hand_calculation_and_edge_cases() -> None:
    """Check hand-calculated Quantization Error, Davies-Bouldin, and Silhouette."""
    X = np.array(
        [
            [1.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
            [0.0, 3.0],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 1, 1])

    metrics = _compute_internal_metrics(X, labels)
    # Cluster 0 centroid=(2,0), distances=[1,1]; Cluster 1 centroid=(0,2), distances=[1,1]
    assert metrics["quantization_error"] == pytest.approx(1.0)
    assert metrics["davies_bouldin"] == pytest.approx(davies_bouldin_score(X, labels))
    assert metrics["silhouette"] == pytest.approx(
        silhouette_score(X, labels, metric="cosine", sample_size=4, random_state=SEED)
    )

    # Single cluster: quantization_error is finite, DB and Silhouette are NaN
    single = _compute_internal_metrics(X, np.zeros(4, dtype=int))
    assert np.isfinite(single["quantization_error"])
    assert np.isnan(single["davies_bouldin"])
    assert np.isnan(single["silhouette"])

    # None labels: all internal metrics are NaN
    none_metrics = _compute_internal_metrics(X, None)
    assert all(np.isnan(v) for v in none_metrics.values())


def test_evaluate_predictions_n_labeled_zero_guard() -> None:
    """When all Top-10 recs are unlabeled, genre_precision@10 must be 0.0 (never NaN)."""
    genres: list[str | None] = ["Rock"] + [None] * 10
    meta = _make_tracks_meta(genres)
    X_cos = np.eye(11, dtype=np.float32)
    preds = {0: list(range(1, 11))}

    res = evaluate_predictions(preds, meta, X_cos, k=10, min_genre_support=1)
    assert res["genre_precision@10"] == pytest.approx(0.0)
    assert np.isfinite(res["genre_precision@10"])
    assert res["unlabeled_rate@10"] == pytest.approx(1.0)
    assert res["coverage@10"] == pytest.approx(10 / 11)


def test_evaluate_predictions_validation_guards() -> None:
    """Self-recommendation, duplicates, wrong length, and out-of-bounds must raise ValueError."""
    meta = _make_tracks_meta(["Rock"] * 12)
    X_cos = np.ones((12, 3), dtype=np.float32)

    # Self-recommendation
    with pytest.raises(ValueError, match="appears in its own"):
        evaluate_predictions({0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, meta, X_cos, k=10)

    # Duplicate recommendation
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_predictions({0: [1, 1, 2, 3, 4, 5, 6, 7, 8, 9]}, meta, X_cos, k=10)

    # Wrong length
    with pytest.raises(ValueError, match="expected k=10"):
        evaluate_predictions({0: [1, 2, 3]}, meta, X_cos, k=10)

    # Out-of-bounds recommendation
    with pytest.raises(ValueError, match="out-of-bounds"):
        evaluate_predictions({0: [1, 2, 3, 4, 5, 6, 7, 8, 9, 99]}, meta, X_cos, k=10)


def test_evaluate_predictions_macro_genre_support_and_artist_rate() -> None:
    """Macro P@10 excludes genres with total support < 50 (e.g., Experimental n=17)."""
    # 60 Rock (0..59), 60 Electronic (60..119), 17 Experimental (120..136)
    genres: list[str | None] = ["Rock"] * 60 + ["Electronic"] * 60 + ["Experimental"] * 17
    artist_ids = [100] * 6 + list(range(200, 200 + len(genres) - 6))
    meta = _make_tracks_meta(genres, artist_ids=artist_ids)

    X_cos = np.zeros((len(genres), 2), dtype=np.float64)
    X_cos[:, 0] = 1.0
    # Zero-norm row check for track 1 (cosine sim with query 0 should be 0.0, never NaN)
    X_cos[1] = 0.0

    # Query 0 (Rock, artist 100): 8 Rock + 2 Electronic; recs 1..5 share artist 100 -> same_artist_rate=0.5
    # Query 60 (Electronic): 4 Electronic + 6 Rock -> P@10 = 0.4
    # Query 120 (Experimental, n=17 < 50): 10 Experimental -> P@10 = 1.0 (must NOT enter macro!)
    preds = {
        0: [1, 2, 3, 4, 5, 6, 7, 8, 60, 61],
        60: [61, 62, 63, 64, 0, 1, 2, 3, 4, 5],
        120: [121, 122, 123, 124, 125, 126, 127, 128, 129, 130],
    }

    res = evaluate_predictions(preds, meta, X_cos, k=10, min_genre_support=50)
    assert res["genre_precision@10"] == pytest.approx((0.8 + 0.4 + 1.0) / 3.0)
    # Macro averages only Rock (0.8) and Electronic (0.4), ignoring Experimental (n=17 < 50)
    assert res["macro_genre_precision@10"] == pytest.approx((0.8 + 0.4) / 2.0)
    assert res["same_artist_rate@10"] == pytest.approx((0.5 + 0.0 + 0.0) / 3.0)
    assert res["unlabeled_rate@10"] == pytest.approx(0.0)
    assert np.isfinite(res["mean_cosine_sim@10"])

    # If threshold exceeds all genres, macro_genre_precision@10 is NaN
    res_high = evaluate_predictions(preds, meta, X_cos, k=10, min_genre_support=500)
    assert np.isnan(res_high["macro_genre_precision@10"])


def test_evaluate_model_schema_and_artist_excl_p10() -> None:
    """evaluate_model returns exact 21 locked columns and computes artist_excl_genre_p10."""

    class _DummyClusterRecommender(BaseRecommender):
        def fit(self, X: np.ndarray) -> _DummyClusterRecommender:
            self._n = X.shape[0]
            return self

        def get_labels(self) -> np.ndarray:
            return np.array([0] * 12 + [1] * 12, dtype=np.int32)

        def recommend(
            self,
            query_indices: np.ndarray,
            k: int = 10,
            artist_ids: np.ndarray | None = None,
            exclude_same_artist: bool = False,
        ) -> dict[int, list[int]]:
            out: dict[int, list[int]] = {}
            for q in query_indices:
                q_int = int(q)
                if exclude_same_artist:
                    assert artist_ids is not None
                    cands = [
                        i
                        for i in range(self._n)
                        if i != q_int and artist_ids[i] != artist_ids[q_int]
                    ]
                else:
                    cands = [i for i in range(self._n) if i != q_int]
                out[q_int] = cands[:k]
            return out

    genres: list[str | None] = ["Rock"] * 12 + ["Jazz"] * 12
    # Tracks 0..10 share artist 1 (all Rock); tracks 11..23 have unique artists
    artist_ids = [1] * 11 + list(range(10, 23))
    meta = _make_tracks_meta(genres, artist_ids=artist_ids)
    X_fit = np.vstack([np.ones((12, 3)) + 0.05 * np.arange(12)[:, None], -np.ones((12, 3)) - 0.05 * np.arange(12)[:, None]])

    row = evaluate_model(
        model=_DummyClusterRecommender(),
        X_fit=X_fit,
        X_eval_internal=X_fit,
        X_eval_cosine=X_fit,
        tracks_meta=meta,
        query_indices=np.array([0]),
        model_name="dummy_km",
        family="clustering",
        feature_set="pca",
        n_clusters=2,
        n_col_clusters=None,
        k=10,
        min_genre_support=10,
    )

    assert tuple(row.keys()) == EVAL_COLUMNS
    assert len(row) == 21
    assert row["n_clusters"] == 2
    assert row["n_col_clusters"] is None
    assert row["purity"] == pytest.approx(1.0)
    assert row["ari"] == pytest.approx(1.0)
    # Without artist exclusion: recs are 1..10 (all Rock, all artist 1) -> P@10 = 1.0, same_artist=1.0
    assert row["genre_precision@10"] == pytest.approx(1.0)
    assert row["same_artist_rate@10"] == pytest.approx(1.0)
    # With artist exclusion: recs are 11 (Rock) + 12..20 (9 Jazz) -> artist_excl_genre_p10 = 0.1
    assert row["artist_excl_genre_p10"] == pytest.approx(0.1)
    assert row["fit_time_s"] >= 0.0
    assert row["query_ms_per_track"] >= 0.0


def test_save_and_load_best_config_roundtrip_and_validation(tmp_path: Path) -> None:
    """Valid best-config JSON round-trips cleanly; invalid schemas raise ValueError."""
    cfg_path = tmp_path / "best_clustering.json"
    valid_cfg = {
        "kmeans": {
            "feature_set": "pca",
            "params": {"n_clusters": 20, "random_state": 42},
            "val_genre_p10": 0.42,
            "val_query_ms": 0.18,
        },
        "ahc_cosine": {
            "feature_set": "std_full",
            "params": {"n_clusters": 16, "linkage": "average"},
            "val_genre_p10": 0.39,
            "val_query_ms": 0.25,
        },
    }

    save_best_config(cfg_path, valid_cfg)
    loaded = load_best_config(cfg_path)
    assert loaded == valid_cfg

    # Invalid feature_set
    bad_fs = {"m": {"feature_set": "raw", "params": {}, "val_genre_p10": 0.1, "val_query_ms": 0.1}}
    with pytest.raises(ValueError, match="feature_set"):
        save_best_config(cfg_path, bad_fs)

    # Missing required key
    bad_missing = {"m": {"feature_set": "pca", "params": {}, "val_genre_p10": 0.1}}
    with pytest.raises(ValueError, match="missing keys"):
        save_best_config(cfg_path, bad_missing)

    # Non-finite metric
    bad_nan = {"m": {"feature_set": "bi_minmax", "params": {}, "val_genre_p10": float("nan"), "val_query_ms": 0.1}}
    with pytest.raises(ValueError, match="finite"):
        save_best_config(cfg_path, bad_nan)

    # Boolean metric rejected
    bad_bool = {"m": {"feature_set": "pca", "params": {}, "val_genre_p10": True, "val_query_ms": 0.1}}
    with pytest.raises(ValueError, match="numeric"):
        save_best_config(cfg_path, bad_bool)

    # Non-dict params
    bad_params = {"m": {"feature_set": "pca", "params": [1, 2], "val_genre_p10": 0.2, "val_query_ms": 0.1}}
    with pytest.raises(ValueError, match="params"):
        save_best_config(cfg_path, bad_params)

    # Missing file on load
    with pytest.raises(FileNotFoundError):
        load_best_config(tmp_path / "does_not_exist.json")


def test_verify_data_manifest_pass_and_tamper_checks(tmp_path: Path) -> None:
    """verify_data_manifest validates seed and all 8 SHA-256 checksums."""
    artifacts_sha256: dict[str, str] = {}
    for name in EXPECTED_PROCESSED_ARTIFACTS:
        p = tmp_path / name
        p.write_bytes(f"payload-{name}".encode("utf-8"))
        artifacts_sha256[name] = compute_file_hash(p, algorithm="sha256")

    manifest = {"seed": SEED, "artifacts_sha256": artifacts_sha256}
    manifest_path = tmp_path / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    verified = verify_data_manifest(tmp_path, expected_seed=SEED)
    assert verified["seed"] == SEED

    # Wrong expected seed
    with pytest.raises(ValueError, match="seed mismatch"):
        verify_data_manifest(tmp_path, expected_seed=SEED + 1)

    # Tampered artifact triggers SHA-256 mismatch
    (tmp_path / "X_pca.npy").write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_data_manifest(tmp_path, expected_seed=SEED)

    # Missing artifact triggers FileNotFoundError
    (tmp_path / "X_pca.npy").unlink()
    with pytest.raises(FileNotFoundError, match="Missing processed artifact"):
        verify_data_manifest(tmp_path, expected_seed=SEED)

    # Missing manifest triggers FileNotFoundError
    manifest_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing data manifest"):
        verify_data_manifest(tmp_path, expected_seed=SEED)
