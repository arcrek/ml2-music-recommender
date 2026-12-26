"""3-layer evaluation harness (Internal, External, RecSys) and best-config I/O."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from src.config import SEED
from src.models.base import _l2_normalize_rows

if TYPE_CHECKING:
    from src.models.base import BaseRecommender

EVAL_COLUMNS: tuple[str, ...] = (
    "model",
    "family",
    "feature_set",
    "n_clusters",
    "n_col_clusters",
    "davies_bouldin",
    "quantization_error",
    "silhouette",
    "purity",
    "rand_index",
    "ari",
    "jaccard",
    "genre_precision@10",
    "macro_genre_precision@10",
    "artist_excl_genre_p10",
    "same_artist_rate@10",
    "unlabeled_rate@10",
    "mean_cosine_sim@10",
    "coverage@10",
    "fit_time_s",
    "query_ms_per_track",
)

_VALID_FEATURE_SETS: frozenset[str] = frozenset({"std_full", "pca", "bi_minmax"})
_REQUIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {"feature_set", "params", "val_genre_p10", "val_query_ms"}
)


def _compute_internal_metrics(
    X_eval_internal: np.ndarray,
    labels: np.ndarray | None,
) -> dict[str, float]:
    """Compute DM3 internal cluster validity metrics on shared X_eval_internal."""
    if labels is None:
        return {
            "davies_bouldin": float("nan"),
            "quantization_error": float("nan"),
            "silhouette": float("nan"),
        }

    X = np.asarray(X_eval_internal, dtype=np.float64)
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(
            f"labels length ({len(y)}) must match X_eval_internal rows ({X.shape[0]})."
        )

    n_samples = len(y)
    if n_samples == 0:
        return {
            "davies_bouldin": float("nan"),
            "quantization_error": float("nan"),
            "silhouette": float("nan"),
        }

    unique_labels, inverse = np.unique(y, return_inverse=True)
    n_unique = len(unique_labels)

    # Quantization error: (1/N) * sum_k sum_{x in C_k} ||x - w_k||_2
    centroids = np.zeros((n_unique, X.shape[1]), dtype=np.float64)
    counts = np.bincount(inverse)
    np.add.at(centroids, inverse, X)
    centroids /= counts[:, None]
    quantization_error = float(np.mean(np.linalg.norm(X - centroids[inverse], axis=1)))

    if n_unique < 2 or n_unique >= n_samples:
        davies_bouldin = float("nan")
        silhouette = float("nan")
    else:
        davies_bouldin = float(davies_bouldin_score(X, y))
        try:
            silhouette = float(
                silhouette_score(
                    X,
                    y,
                    metric="cosine",
                    sample_size=min(3000, n_samples),
                    random_state=SEED,
                )
            )
        except ValueError:
            silhouette = float("nan")

    return {
        "davies_bouldin": davies_bouldin,
        "quantization_error": quantization_error,
        "silhouette": silhouette,
    }


def _compute_external_metrics(
    tracks_meta: pd.DataFrame,
    labels: np.ndarray | None,
) -> dict[str, float]:
    """Compute DM3 external cluster metrics on labeled tracks via O(N + KL) contingency matrix."""
    if labels is None:
        return {
            "purity": float("nan"),
            "rand_index": float("nan"),
            "ari": float("nan"),
            "jaccard": float("nan"),
        }

    y_all = np.asarray(labels)
    if y_all.ndim != 1 or len(y_all) != len(tracks_meta):
        raise ValueError(
            f"labels length ({len(y_all)}) must match tracks_meta rows ({len(tracks_meta)})."
        )

    labeled_mask = tracks_meta["is_labeled"].to_numpy(dtype=bool)
    y_true = tracks_meta.loc[labeled_mask, "genre_top"].to_numpy()
    y_pred = y_all[labeled_mask]
    n_lbl = len(y_true)
    if n_lbl == 0:
        return {
            "purity": float("nan"),
            "rand_index": float("nan"),
            "ari": float("nan"),
            "jaccard": float("nan"),
        }

    C = contingency_matrix(y_true, y_pred).astype(np.int64)
    purity = float(np.sum(np.max(C, axis=0)) / n_lbl)

    total_pairs = int(n_lbl) * (int(n_lbl) - 1) // 2
    n11 = int(np.sum(C * (C - 1) // 2))
    row_sums = C.sum(axis=1, dtype=np.int64)
    col_sums = C.sum(axis=0, dtype=np.int64)
    n10 = int(np.sum(row_sums * (row_sums - 1) // 2)) - n11
    n01 = int(np.sum(col_sums * (col_sums - 1) // 2)) - n11
    n00 = total_pairs - n11 - n10 - n01

    rand_index = float("nan") if total_pairs == 0 else float((n00 + n11) / total_pairs)
    jaccard_denom = n11 + n10 + n01
    jaccard = 0.0 if jaccard_denom == 0 else float(n11 / jaccard_denom)
    ari = float(adjusted_rand_score(y_true, y_pred))

    return {
        "purity": purity,
        "rand_index": rand_index,
        "ari": ari,
        "jaccard": jaccard,
    }


def _validate_tracks_meta_alignment(tracks_meta: pd.DataFrame) -> None:
    """Ensure tracks_meta follows canonical 0..N-1 row_idx ordering when row_idx is present."""
    if "row_idx" in tracks_meta.columns:
        expected = np.arange(len(tracks_meta), dtype=np.int64)
        actual = tracks_meta["row_idx"].to_numpy(dtype=np.int64)
        if not np.array_equal(actual, expected):
            raise ValueError(
                "tracks_meta['row_idx'] must be canonically ordered 0..N-1 to align with feature matrices."
            )


def _extract_top_genre_sets(tracks_meta: pd.DataFrame) -> list[frozenset[str]]:
    """Resolve per-track top-level genre sets from genres_top_all (or fallback genre_top)."""
    if "genres_top_all" in tracks_meta.columns:
        resolved: list[frozenset[str]] = []
        for raw_all, raw_top in zip(
            tracks_meta["genres_top_all"].tolist(),
            tracks_meta["genre_top"].tolist(),
        ):
            parts = (
                [g.strip() for g in str(raw_all).split("|") if g.strip()]
                if raw_all is not None and not pd.isna(raw_all)
                else []
            )
            if not parts and raw_top is not None and not pd.isna(raw_top):
                top_str = str(raw_top).strip()
                if top_str:
                    parts = [top_str]
            resolved.append(frozenset(parts))
        return resolved

    return [
        frozenset([str(g).strip()])
        if (g is not None and not pd.isna(g) and str(g).strip())
        else frozenset()
        for g in tracks_meta["genre_top"].tolist()
    ]


def evaluate_predictions(
    preds: dict[int, list[int]],
    tracks_meta: pd.DataFrame,
    X_eval_cosine: np.ndarray,
    k: int = 10,
    min_genre_support: int = 50,
) -> dict[str, float]:
    """Validate Top-k recommendations and compute RecSys evaluation metrics."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not preds:
        raise ValueError("preds must be a non-empty mapping.")

    _validate_tracks_meta_alignment(tracks_meta)
    n_tracks = len(tracks_meta)
    X_cos = np.asarray(X_eval_cosine)
    if X_cos.ndim != 2 or X_cos.shape[0] != n_tracks:
        raise ValueError(
            f"X_eval_cosine shape {X_cos.shape} does not match tracks_meta rows ({n_tracks})."
        )

    is_labeled = tracks_meta["is_labeled"].to_numpy(dtype=bool)
    genres = tracks_meta["genre_top"].to_numpy(dtype=object)
    top_genre_sets = _extract_top_genre_sets(tracks_meta)
    has_top_genres = np.asarray([len(s) > 0 for s in top_genre_sets], dtype=bool)
    artist_ids = tracks_meta["artist_id"].to_numpy()

    cos_dtype = np.float64 if X_cos.dtype == np.float64 else np.float32
    X_norm = _l2_normalize_rows(X_cos.astype(cos_dtype, copy=False))

    genre_counts = tracks_meta.loc[is_labeled, "genre_top"].value_counts()
    eligible_genres = set(
        genre_counts[genre_counts >= min_genre_support].index.tolist()
    )

    q_p10_scores: list[float] = []
    unlabeled_rates: list[float] = []
    same_artist_rates: list[float] = []
    cosine_sims: list[float] = []
    unique_recs: set[int] = set()
    per_genre_scores: dict[Any, list[float]] = {}

    for raw_q, recs in preds.items():
        q = int(raw_q)
        if q < 0 or q >= n_tracks:
            raise ValueError(f"Query index {q} out of bounds [0, {n_tracks}).")
        if len(recs) != k:
            raise ValueError(
                f"Query {q} returned {len(recs)} recommendations, expected k={k}."
            )

        rec_ints = [int(r) for r in recs]
        if len(set(rec_ints)) != k:
            raise ValueError(f"Query {q} contains duplicate recommendations.")
        if q in rec_ints:
            raise ValueError(f"Query {q} appears in its own Top-{k} recommendations.")
        if any(r < 0 or r >= n_tracks for r in rec_ints):
            raise ValueError(f"Query {q} contains out-of-bounds recommendation index.")

        rec_arr = np.asarray(rec_ints, dtype=np.int64)
        n_covered = int(np.sum(has_top_genres[rec_arr]))

        # Multi-label FMA top-genre match: credit recommendations containing query's genre_top.
        if n_covered == 0 or not is_labeled[q]:
            q_p10 = 0.0
        else:
            q_genre = str(genres[q])
            hits = sum(1 for r in rec_ints if q_genre in top_genre_sets[r])
            q_p10 = hits / k

        q_p10_scores.append(q_p10)
        unlabeled_rates.append((k - n_covered) / k)
        same_artist_rates.append(float(np.mean(artist_ids[rec_arr] == artist_ids[q])))
        cosine_sims.append(float(np.mean(X_norm[rec_arr] @ X_norm[q])))
        unique_recs.update(rec_ints)

        if is_labeled[q] and genres[q] in eligible_genres:
            per_genre_scores.setdefault(genres[q], []).append(q_p10)

    if per_genre_scores:
        macro_p10 = float(
            np.mean([float(np.mean(scores)) for scores in per_genre_scores.values()])
        )
    else:
        macro_p10 = float("nan")

    return {
        "genre_precision@10": float(np.mean(q_p10_scores)),
        "macro_genre_precision@10": macro_p10,
        "same_artist_rate@10": float(np.mean(same_artist_rates)),
        "unlabeled_rate@10": float(np.mean(unlabeled_rates)),
        "mean_cosine_sim@10": float(np.mean(cosine_sims)),
        "coverage@10": float(len(unique_recs) / n_tracks),
    }


def _validate_prediction_keys(
    preds: dict[int, list[int]],
    expected_queries: set[int],
    pass_name: str,
) -> None:
    """Verify recommendation dict covers the exact set of requested query indices."""
    returned_keys = {int(q) for q in preds.keys()}
    if len(preds) != len(returned_keys) or returned_keys != expected_queries:
        missing = sorted(expected_queries - returned_keys)
        extra = sorted(returned_keys - expected_queries)
        raise ValueError(
            f"{pass_name} prediction keys do not match query_indices "
            f"(missing={missing[:5]}, extra={extra[:5]})."
        )


def evaluate_model(
    model: BaseRecommender,
    X_fit: np.ndarray,
    X_eval_internal: np.ndarray,
    X_eval_cosine: np.ndarray,
    tracks_meta: pd.DataFrame,
    query_indices: np.ndarray,
    model_name: str,
    family: str,
    feature_set: str,
    n_clusters: int | None = None,
    n_col_clusters: int | None = None,
    k: int = 10,
    min_genre_support: int = 50,
) -> dict[str, Any]:
    """Fit and evaluate a recommender across Internal, External, and RecSys layers."""
    _validate_tracks_meta_alignment(tracks_meta)
    n_tracks = len(tracks_meta)

    for name, mat in (
        ("X_fit", X_fit),
        ("X_eval_internal", X_eval_internal),
        ("X_eval_cosine", X_eval_cosine),
    ):
        arr = np.asarray(mat)
        if arr.ndim != 2 or arr.shape[0] != n_tracks:
            raise ValueError(
                f"{name} shape {arr.shape} does not match tracks_meta rows ({n_tracks})."
            )

    q_arr = np.asarray(query_indices, dtype=np.int64)
    if q_arr.ndim != 1 or len(q_arr) == 0:
        raise ValueError("query_indices must be a non-empty 1D array.")
    if len(np.unique(q_arr)) != len(q_arr):
        raise ValueError("query_indices must not contain duplicates.")
    if np.any(q_arr < 0) or np.any(q_arr >= n_tracks):
        raise ValueError(f"query_indices must be in [0, {n_tracks}).")

    expected_queries = {int(q) for q in q_arr.tolist()}
    artist_ids = tracks_meta["artist_id"].to_numpy()

    fit_start = time.perf_counter()
    model.fit(X_fit)
    fit_time_s = float(time.perf_counter() - fit_start)

    labels = model.get_labels()
    internal = _compute_internal_metrics(X_eval_internal, labels)
    external = _compute_external_metrics(tracks_meta, labels)

    query_start = time.perf_counter()
    preds = model.recommend(
        q_arr, k=k, artist_ids=artist_ids, exclude_same_artist=False
    )
    query_ms_per_track = float((time.perf_counter() - query_start) * 1000.0 / len(q_arr))
    _validate_prediction_keys(preds, expected_queries, "Standard")

    recsys = evaluate_predictions(
        preds=preds,
        tracks_meta=tracks_meta,
        X_eval_cosine=X_eval_cosine,
        k=k,
        min_genre_support=min_genre_support,
    )

    preds_no_artist = model.recommend(
        q_arr, k=k, artist_ids=artist_ids, exclude_same_artist=True
    )
    _validate_prediction_keys(preds_no_artist, expected_queries, "Artist-excluded")
    recsys_no_artist = evaluate_predictions(
        preds=preds_no_artist,
        tracks_meta=tracks_meta,
        X_eval_cosine=X_eval_cosine,
        k=k,
        min_genre_support=min_genre_support,
    )
    if recsys_no_artist["same_artist_rate@10"] > 0.0:
        raise ValueError(
            "Model violated exclude_same_artist=True "
            f"(same_artist_rate@10={recsys_no_artist['same_artist_rate@10']:.4f})."
        )

    row: dict[str, Any] = {
        "model": model_name,
        "family": family,
        "feature_set": feature_set,
        "n_clusters": n_clusters,
        "n_col_clusters": n_col_clusters,
        **internal,
        **external,
        "genre_precision@10": recsys["genre_precision@10"],
        "macro_genre_precision@10": recsys["macro_genre_precision@10"],
        "artist_excl_genre_p10": recsys_no_artist["genre_precision@10"],
        "same_artist_rate@10": recsys["same_artist_rate@10"],
        "unlabeled_rate@10": recsys["unlabeled_rate@10"],
        "mean_cosine_sim@10": recsys["mean_cosine_sim@10"],
        "coverage@10": recsys["coverage@10"],
        "fit_time_s": fit_time_s,
        "query_ms_per_track": query_ms_per_track,
    }
    return {col: row[col] for col in EVAL_COLUMNS}


def _validate_best_configs(configs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate locked best_{clustering,biclustering}.json schema."""
    if not isinstance(configs, dict) or not configs:
        raise ValueError("configs must be a non-empty dict mapping model_key to config.")

    validated: dict[str, dict[str, Any]] = {}
    for model_key, entry in configs.items():
        if not isinstance(model_key, str) or not model_key.strip():
            raise ValueError(f"Invalid model key: {model_key!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Config for '{model_key}' must be a dict.")

        missing = _REQUIRED_CONFIG_KEYS - set(entry.keys())
        if missing:
            raise ValueError(f"Config for '{model_key}' is missing keys: {sorted(missing)}")
        extra = set(entry.keys()) - _REQUIRED_CONFIG_KEYS
        if extra:
            raise ValueError(f"Config for '{model_key}' has unexpected keys: {sorted(extra)}")

        feature_set = entry["feature_set"]
        if not isinstance(feature_set, str) or feature_set not in _VALID_FEATURE_SETS:
            raise ValueError(
                f"Invalid feature_set {feature_set!r} for '{model_key}'; "
                f"expected one of {sorted(_VALID_FEATURE_SETS)}."
            )

        params = entry["params"]
        if not isinstance(params, dict):
            raise ValueError(f"'params' for '{model_key}' must be a dict.")

        numeric_values: dict[str, float] = {}
        for num_key in ("val_genre_p10", "val_query_ms"):
            val = entry[num_key]
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                raise ValueError(f"'{num_key}' for '{model_key}' must be numeric.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"'{num_key}' for '{model_key}' must be finite, got {val!r}.")
            numeric_values[num_key] = fval

        if not (0.0 <= numeric_values["val_genre_p10"] <= 1.0):
            raise ValueError(
                f"'val_genre_p10' for '{model_key}' must be in [0, 1], "
                f"got {numeric_values['val_genre_p10']!r}."
            )
        if numeric_values["val_query_ms"] < 0.0:
            raise ValueError(
                f"'val_query_ms' for '{model_key}' must be >= 0, "
                f"got {numeric_values['val_query_ms']!r}."
            )

        validated[model_key] = {
            "feature_set": feature_set,
            "params": params,
            "val_genre_p10": numeric_values["val_genre_p10"],
            "val_query_ms": numeric_values["val_query_ms"],
        }

    return validated


def select_best_pareto(
    df: pd.DataFrame,
    model_names: list[str],
    baseline_ms: dict[str, float],
    latency_ratio: float = 0.25,
    min_coverage: float = 0.30,
) -> pd.Series:
    """Select best validation config strictly within Pareto latency & coverage bounds.

    Raises ValueError before any best_*.json overwrite if no candidate satisfies both
    query_ms_per_track <= latency_ratio * baseline_ms[feature_set] and
    coverage@10 >= min_coverage.
    """
    if (
        isinstance(latency_ratio, bool)
        or not isinstance(latency_ratio, (int, float, np.number))
        or not math.isfinite(float(latency_ratio))
        or float(latency_ratio) <= 0.0
    ):
        raise ValueError(f"latency_ratio must be finite and > 0, got {latency_ratio!r}.")
    if (
        isinstance(min_coverage, bool)
        or not isinstance(min_coverage, (int, float, np.number))
        or not math.isfinite(float(min_coverage))
        or not (0.0 <= float(min_coverage) <= 1.0)
    ):
        raise ValueError(f"min_coverage must be finite and in [0, 1], got {min_coverage!r}.")
    if not model_names:
        raise ValueError("model_names must be a non-empty sequence.")

    required_cols = {
        "model",
        "feature_set",
        "query_ms_per_track",
        "coverage@10",
        "artist_excl_genre_p10",
        "genre_precision@10",
    }
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Validation table is missing required columns: {missing_cols}.")

    sub = df[df["model"].isin(model_names)].copy()
    if sub.empty:
        raise ValueError(f"No validation rows found for model(s) {model_names}.")

    feature_sets = sorted(set(sub["feature_set"].astype(str)))
    missing_fs = [fs for fs in feature_sets if fs not in baseline_ms]
    if missing_fs:
        raise ValueError(f"Missing baseline latency for feature_set(s): {missing_fs}.")

    ceilings: dict[str, float] = {}
    for fs in feature_sets:
        base_val = baseline_ms[fs]
        if (
            isinstance(base_val, bool)
            or not isinstance(base_val, (int, float, np.number))
            or not math.isfinite(float(base_val))
            or float(base_val) <= 0.0
        ):
            raise ValueError(
                f"baseline_ms[{fs!r}] must be finite and > 0, got {base_val!r}."
            )
        ceilings[fs] = float(latency_ratio) * float(base_val)

    sub["latency_ceiling_ms"] = sub["feature_set"].astype(str).map(ceilings)
    latency_vals = pd.to_numeric(sub["query_ms_per_track"], errors="coerce")
    coverage_vals = pd.to_numeric(sub["coverage@10"], errors="coerce")
    artist_p10_vals = pd.to_numeric(sub["artist_excl_genre_p10"], errors="coerce")
    genre_p10_vals = pd.to_numeric(sub["genre_precision@10"], errors="coerce")

    finite_mask = (
        np.isfinite(latency_vals)
        & np.isfinite(coverage_vals)
        & np.isfinite(artist_p10_vals)
        & np.isfinite(genre_p10_vals)
    )
    valid = sub[
        finite_mask
        & (latency_vals <= sub["latency_ceiling_ms"])
        & (coverage_vals >= float(min_coverage))
    ]
    if valid.empty:
        rounded_ceilings = {fs: round(val, 6) for fs, val in ceilings.items()}
        min_ms = float(latency_vals[np.isfinite(latency_vals)].min()) if np.any(np.isfinite(latency_vals)) else float("nan")
        max_cov = float(coverage_vals[np.isfinite(coverage_vals)].max()) if np.any(np.isfinite(coverage_vals)) else float("nan")
        raise ValueError(
            f"No Pareto-valid configuration found for model(s) {model_names}: "
            f"require query_ms_per_track <= {float(latency_ratio):.2f} * baseline_ms ({rounded_ceilings}) "
            f"and coverage@10 >= {float(min_coverage):.2f} "
            f"(observed min query_ms={min_ms:.6f}, max coverage@10={max_cov:.4f})."
        )

    return valid.sort_values(
        by=["artist_excl_genre_p10", "genre_precision@10", "query_ms_per_track"],
        ascending=[False, False, True],
    ).iloc[0]


def save_best_config(path: Path | str, configs: dict[str, dict[str, Any]]) -> Path:
    """Validate and save model selection configs as strict JSON (no NaN/Inf)."""
    validated = _validate_best_configs(configs)
    serialized = json.dumps(validated, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(serialized, encoding="utf-8")
    return target


def load_best_config(path: Path | str) -> dict[str, dict[str, Any]]:
    """Load and validate model selection configs from JSON."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Config file not found: {target}")
    try:
        def _reject_non_finite_constant(token: str) -> Any:
            raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in {target}")

        data = json.loads(
            target.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {target}: {exc}") from exc
    return _validate_best_configs(data)
