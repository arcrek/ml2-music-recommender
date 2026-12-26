"""Lecture-aligned 3-layer evaluation harness (Internal, External, RecSys — DM3)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix

if TYPE_CHECKING:
    from src.models.base import BaseRecommender

EVAL_COLUMNS: tuple[str, ...] = (
    "model",
    "family",
    "feature_set",
    "n_clusters",
    "quantization_error",
    "davies_bouldin",
    "purity",
    "nmi",
    "rand_index",
    "jaccard",
    "ari",
    "genre_precision@10",
    "artist_excl_genre_p10",
    "coverage@10",
    "fit_time_s",
    "query_ms_per_track",
)


def compute_internal_metrics(
    X_pca: np.ndarray,
    labels: np.ndarray | None,
) -> dict[str, float]:
    """DM3 Internal validation on shared PCA space: Quantization Error & Davies-Bouldin."""
    if labels is None:
        return {"quantization_error": float("nan"), "davies_bouldin": float("nan")}

    X = np.asarray(X_pca, dtype=np.float64)
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != X.shape[0] or len(y) == 0:
        raise ValueError("labels must be a non-empty 1D array matching X_pca rows.")

    unique_labels, inverse = np.unique(y, return_inverse=True)
    n_unique = len(unique_labels)

    centroids = np.zeros((n_unique, X.shape[1]), dtype=np.float64)
    np.add.at(centroids, inverse, X)
    centroids /= np.bincount(inverse)[:, None]
    quantization_error = float(np.mean(np.linalg.norm(X - centroids[inverse], axis=1)))

    davies_bouldin = (
        float("nan")
        if (n_unique < 2 or n_unique >= len(y))
        else float(davies_bouldin_score(X, y))
    )
    return {
        "quantization_error": quantization_error,
        "davies_bouldin": davies_bouldin,
    }


def compute_external_metrics(
    tracks_meta: pd.DataFrame,
    labels: np.ndarray | None,
) -> dict[str, float]:
    """DM3 External validation on single-label tracks: Accuracy/Purity, NMI, Rand, Jaccard, ARI."""
    nan_out = {
        "purity": float("nan"),
        "nmi": float("nan"),
        "rand_index": float("nan"),
        "jaccard": float("nan"),
        "ari": float("nan"),
    }
    if labels is None:
        return nan_out

    y_all = np.asarray(labels)
    if y_all.ndim != 1 or len(y_all) != len(tracks_meta):
        raise ValueError("labels length must match tracks_meta rows.")

    labeled_mask = tracks_meta["is_labeled"].to_numpy(dtype=bool)
    y_true = tracks_meta.loc[labeled_mask, "genre_top"].astype(str).to_numpy()
    y_pred = y_all[labeled_mask]
    n_lbl = len(y_true)
    if n_lbl == 0:
        return nan_out

    C = contingency_matrix(y_true, y_pred).astype(np.int64)
    purity = float(np.sum(np.max(C, axis=0)) / n_lbl)
    nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="geometric"))

    total_pairs = n_lbl * (n_lbl - 1) // 2
    n11 = int(np.sum(C * (C - 1) // 2))
    row_sums = C.sum(axis=1, dtype=np.int64)
    col_sums = C.sum(axis=0, dtype=np.int64)
    n10 = int(np.sum(row_sums * (row_sums - 1) // 2)) - n11
    n01 = int(np.sum(col_sums * (col_sums - 1) // 2)) - n11
    n00 = total_pairs - n11 - n10 - n01

    rand_index = float("nan") if total_pairs == 0 else float((n00 + n11) / total_pairs)
    denom = n11 + n10 + n01
    jaccard = 0.0 if denom == 0 else float(n11 / denom)
    ari = float(adjusted_rand_score(y_true, y_pred))

    return {
        "purity": purity,
        "nmi": nmi,
        "rand_index": rand_index,
        "jaccard": jaccard,
        "ari": ari,
    }


def extract_top_genre_sets(tracks_meta: pd.DataFrame) -> list[frozenset[str]]:
    """Extract per-track root genre sets from pipe-joined genres_top_all (or genre_top)."""
    if "genres_top_all" in tracks_meta.columns:
        out: list[frozenset[str]] = []
        for raw_all, raw_top in zip(
            tracks_meta["genres_top_all"].tolist(), tracks_meta["genre_top"].tolist()
        ):
            parts = (
                [g.strip() for g in str(raw_all).split("|") if g.strip()]
                if raw_all is not None and not pd.isna(raw_all)
                else []
            )
            if not parts and raw_top is not None and not pd.isna(raw_top):
                parts = [str(raw_top).strip()]
            out.append(frozenset(parts))
        return out

    return [
        frozenset([str(g).strip()]) if (g is not None and not pd.isna(g)) else frozenset()
        for g in tracks_meta["genre_top"].tolist()
    ]


def evaluate_predictions(
    preds: dict[int, list[int]],
    tracks_meta: pd.DataFrame,
    k: int = 10,
) -> dict[str, float]:
    """Validate Top-k recommendations and compute Multi-Label Genre P@k & Coverage@k."""
    if k <= 0 or not preds:
        raise ValueError("k must be positive and preds must be non-empty.")

    n_tracks = len(tracks_meta)
    is_labeled = tracks_meta["is_labeled"].to_numpy(dtype=bool)
    genres = tracks_meta["genre_top"].to_numpy(dtype=object)
    top_sets = extract_top_genre_sets(tracks_meta)
    artist_ids = tracks_meta["artist_id"].to_numpy()

    p_scores: list[float] = []
    same_artist: list[float] = []
    unique_recs: set[int] = set()

    for raw_q, recs in preds.items():
        q = int(raw_q)
        rec_ints = [int(r) for r in recs]
        if len(rec_ints) != k or len(set(rec_ints)) != k or q in rec_ints:
            raise ValueError(f"Invalid Top-{k} recommendation list for query {q}.")
        if any(r < 0 or r >= n_tracks for r in rec_ints):
            raise ValueError(f"Out-of-bounds recommendation index for query {q}.")

        if is_labeled[q]:
            q_genre = str(genres[q])
            p_scores.append(sum(1 for r in rec_ints if q_genre in top_sets[r]) / k)
        else:
            p_scores.append(0.0)

        rec_arr = np.asarray(rec_ints, dtype=np.int64)
        same_artist.append(float(np.mean(artist_ids[rec_arr] == artist_ids[q])))
        unique_recs.update(rec_ints)

    return {
        "genre_precision@10": float(np.mean(p_scores)),
        "same_artist_rate@10": float(np.mean(same_artist)),
        "coverage@10": float(len(unique_recs) / n_tracks),
    }


def evaluate_model(
    model: BaseRecommender,
    X_fit: np.ndarray,
    X_pca: np.ndarray,
    tracks_meta: pd.DataFrame,
    query_indices: np.ndarray,
    model_name: str,
    family: str,
    feature_set: str,
    n_clusters: int | None = None,
    k: int = 10,
    return_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[bool, dict[int, list[int]]]]:
    """Fit and evaluate a recommender across Internal, External, and RecSys layers."""
    q_arr = np.asarray(query_indices, dtype=np.int64)
    expected_q = {int(q) for q in q_arr.tolist()}
    artist_ids = tracks_meta["artist_id"].to_numpy()

    t0 = time.perf_counter()
    model.fit(X_fit)
    fit_time_s = float(time.perf_counter() - t0)

    labels = model.get_labels()
    internal = compute_internal_metrics(X_pca, labels)
    external = compute_external_metrics(tracks_meta, labels)

    q0 = time.perf_counter()
    preds_std = model.recommend(q_arr, k=k, artist_ids=artist_ids, exclude_same_artist=False)
    query_ms = float((time.perf_counter() - q0) * 1000.0 / len(q_arr))
    if set(preds_std.keys()) != expected_q:
        raise ValueError("Standard recommendations missing requested query indices.")
    rec_std = evaluate_predictions(preds_std, tracks_meta, k=k)

    preds_excl = model.recommend(q_arr, k=k, artist_ids=artist_ids, exclude_same_artist=True)
    if set(preds_excl.keys()) != expected_q:
        raise ValueError("Artist-excluded recommendations missing requested query indices.")
    rec_excl = evaluate_predictions(preds_excl, tracks_meta, k=k)
    if rec_excl["same_artist_rate@10"] > 0.0:
        raise ValueError("Model violated exclude_same_artist=True.")

    row: dict[str, Any] = {
        "model": model_name,
        "family": family,
        "feature_set": feature_set,
        "n_clusters": n_clusters,
        **internal,
        **external,
        "genre_precision@10": rec_std["genre_precision@10"],
        "artist_excl_genre_p10": rec_excl["genre_precision@10"],
        "coverage@10": rec_std["coverage@10"],
        "fit_time_s": fit_time_s,
        "query_ms_per_track": query_ms,
    }
    ordered = {col: row[col] for col in EVAL_COLUMNS}
    if return_predictions:
        return ordered, {False: preds_std, True: preds_excl}
    return ordered


def select_best_config(df: pd.DataFrame) -> pd.Series:
    """Deterministically select the validation config maximizing Artist-Excluded Genre P@10."""
    if df.empty:
        raise ValueError("Validation results table must not be empty.")
    return df.sort_values(
        by=["artist_excl_genre_p10", "genre_precision@10", "n_clusters"],
        ascending=[False, False, True],
    ).iloc[0]


def save_best_config(path: Path | str, config: dict[str, Any]) -> Path:
    """Write selected validation configuration to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def load_best_config(path: Path | str) -> dict[str, Any]:
    """Load selected validation configuration from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
