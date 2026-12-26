"""Unified final test evaluation, EchoNest-8 feature ablation, and Top-10 case studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, RESULTS_DIR, SEED
from src.data_prep import load_processed_data
from src.evaluate import (
    EVAL_COLUMNS,
    evaluate_model,
    extract_top_genre_sets,
    load_best_config,
)
from src.models.base import l2_normalize_rows
from src.models.baseline import CosineKNNBaseline
from src.models.biclustering import SpectralCoclusteringRecommender
from src.models.clustering import AgglomerativeRecommender


def select_seed_queries(meta: pd.DataFrame, queries: np.ndarray) -> list[int]:
    """Deterministically pick one test query track from 4 contrasting musical genres."""
    pool = meta.iloc[queries].sort_values("track_id")
    genres = [
        "Rock",
        "Electronic",
        "Hip-Hop",
        "Classical" if "Classical" in set(pool["genre_top"]) else "Folk",
    ]
    return [int(pool.loc[pool["genre_top"] == g, "row_idx"].iloc[0]) for g in genres]


def compute_per_genre_metrics(
    meta: pd.DataFrame,
    queries: np.ndarray,
    predictions: dict[bool, dict[int, list[int]]],
    model_name: str,
) -> pd.DataFrame:
    """Break down Multi-Label P@10 and Artist-Excluded P@10 across all 12 FMA genres."""
    q_genres = meta["genre_top"].fillna("").astype(str).to_numpy()
    top_sets = extract_top_genre_sets(meta)
    support = meta.loc[meta["is_labeled"], "genre_top"].value_counts()

    scores = pd.DataFrame({"genre": q_genres[queries]})
    for excluded, col in ((False, "genre_precision@10"), (True, "artist_excl_genre_p10")):
        recs = [predictions[excluded][int(q)] for q in queries]
        scores[col] = [
            sum(1.0 for r in rec_list if qg in top_sets[int(r)]) / len(rec_list)
            for qg, rec_list in zip(q_genres[queries], recs)
        ]

    grouped = scores.groupby("genre")
    table = grouped.mean().reindex(support.index.rename("genre"))
    table["n_queries"] = grouped.size().reindex(table.index, fill_value=0)
    table["n_catalog"] = support
    table.insert(0, "model", model_name)
    return table.reset_index()


def build_case_study_rows(
    meta: pd.DataFrame,
    seeds: list[int],
    X_std_norm: np.ndarray,
    predictions: dict[bool, dict[int, list[int]]],
    model_name: str,
) -> list[dict[str, Any]]:
    """Collect Top-10 recommendation tables for qualitative inspection across 4 seed songs."""
    top_sets = extract_top_genre_sets(meta)
    rows: list[dict[str, Any]] = []
    for q in seeds:
        seed = meta.iloc[q]
        for excluded, preds in predictions.items():
            for rank, idx in enumerate(preds[q], start=1):
                track = meta.iloc[idx]
                rows.append(
                    {
                        "model": model_name,
                        "seed_id": int(seed["track_id"]),
                        "seed_genre": str(seed["genre_top"]),
                        "seed_title": str(seed["title"]),
                        "seed_artist": str(seed["artist"]),
                        "seed_bpm": float(seed["tempo"]),
                        "exclude_same_artist": bool(excluded),
                        "rank": rank,
                        "track_id": int(track["track_id"]),
                        "title": str(track["title"]),
                        "artist": str(track["artist"]),
                        "genres_top_all": str(track["genres_top_all"]),
                        "genre_match": bool(str(seed["genre_top"]) in top_sets[idx]),
                        "bpm": float(track["tempo"]),
                        "cosine_sim": float(X_std_norm[q] @ X_std_norm[idx]),
                    }
                )
    return rows


def build_bicluster_profile_rows(
    model: SpectralCoclusteringRecommender,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Export top 8 signature audio features (with signed Z-scores) of the 4 largest co-clusters."""
    assert model.row_labels_ is not None
    ids, sizes = np.unique(model.row_labels_, return_counts=True)
    rows: list[dict[str, Any]] = []
    for cid in ids[np.argsort(-sizes, kind="stable")[:4]]:
        profile = model.get_bicluster_profile(int(cid), feature_names, top_features=8)
        for rank, feat in enumerate(profile["top_features"], start=1):
            rows.append(
                {
                    "row_cluster": int(cid),
                    "n_tracks": profile["n_tracks"],
                    "n_matched_cols": len(profile["matched_col_indices"]),
                    "rank": rank,
                    **feat,
                }
            )
    return rows


def run_final_eval(
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Evaluate locked models on the 849 artist-disjoint test queries and save CSV tables."""
    proc_path, res_path = Path(processed_dir), Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    data = load_processed_data(proc_path)
    X_std, X_pca, X_minmax = data["X_std"], data["X_pca"], data["X_minmax"]
    meta = data["tracks_meta"]
    test_q = data["test_queries"]
    feature_names = data["feature_names"]
    X_std_norm = l2_normalize_rows(X_std)

    best_clust = load_best_config(res_path / "best_clustering.json")["agglomerative"]
    best_bi = load_best_config(res_path / "best_biclustering.json")["spectral_coclustering"]
    ahc_params = dict(best_clust["params"])
    bi_params = dict(best_bi["params"])

    seeds = select_seed_queries(meta, test_q)
    overall_rows: list[dict[str, Any]] = []
    genre_tables: list[pd.DataFrame] = []
    case_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []

    main_specs = [
        ("cosine_knn", "baseline", "std", X_std, CosineKNNBaseline(), None),
        (
            "agglomerative",
            "one_way_clustering",
            "pca",
            X_pca,
            AgglomerativeRecommender(**ahc_params),
            ahc_params["n_clusters"],
        ),
        (
            "spectral_coclustering",
            "biclustering",
            "minmax",
            X_minmax,
            SpectralCoclusteringRecommender(**bi_params),
            bi_params["n_clusters"],
        ),
    ]

    for name, family, space, X_fit, model, k_val in main_specs:
        row, preds = evaluate_model(
            model=model,
            X_fit=X_fit,
            X_pca=X_pca,
            tracks_meta=meta,
            query_indices=test_q,
            model_name=name,
            family=family,
            feature_set=space,
            n_clusters=k_val,
            return_predictions=True,
        )
        overall_rows.append(row)
        genre_tables.append(compute_per_genre_metrics(meta, test_q, preds, name))
        case_rows.extend(build_case_study_rows(meta, seeds, X_std_norm, preds, name))
        if isinstance(model, SpectralCoclusteringRecommender):
            profile_rows.extend(build_bicluster_profile_rows(model, feature_names))

    # EchoNest-8 ablation: slice the first 8 columns (echo_*) directly in memory
    X_echo_std = X_std[:, :8]
    X_echo_minmax = X_minmax[:, :8]
    echo_rows: list[dict[str, Any]] = []
    echo_specs = [
        ("cosine_knn", "baseline", "echo_std", X_echo_std, CosineKNNBaseline(), None),
        (
            "agglomerative",
            "one_way_clustering",
            "echo_std",
            X_echo_std,
            AgglomerativeRecommender(n_clusters=ahc_params["n_clusters"], linkage="ward"),
            ahc_params["n_clusters"],
        ),
        (
            "spectral_coclustering",
            "biclustering",
            "echo_minmax",
            X_echo_minmax,
            SpectralCoclusteringRecommender(
                n_clusters=min(8, bi_params["n_clusters"]),
                n_init=10,
                random_state=SEED,
            ),
            min(8, bi_params["n_clusters"]),
        ),
    ]
    for name, family, space, X_fit, model, k_val in echo_specs:
        echo_row = evaluate_model(
            model=model,
            X_fit=X_fit,
            X_pca=X_pca,
            tracks_meta=meta,
            query_indices=test_q,
            model_name=name,
            family=family,
            feature_set=space,
            n_clusters=k_val,
        )
        echo_rows.append(echo_row)

    overall_df = pd.DataFrame(overall_rows, columns=list(EVAL_COLUMNS))
    ablation_df = pd.concat(
        [
            overall_df.assign(input_group="Unified-155 (EchoNest + Librosa)"),
            pd.DataFrame(echo_rows, columns=list(EVAL_COLUMNS)).assign(input_group="EchoNest-8"),
        ],
        ignore_index=True,
    )

    overall_df.to_csv(res_path / "test_metrics_overall.csv", index=False)
    pd.concat(genre_tables, ignore_index=True).to_csv(
        res_path / "test_metrics_by_genre.csv", index=False
    )
    ablation_df.to_csv(res_path / "ablation_features.csv", index=False)
    pd.DataFrame(case_rows).to_csv(res_path / "case_studies.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(res_path / "bicluster_profiles.csv", index=False)
    return overall_df


if __name__ == "__main__":
    print(run_final_eval().to_string(index=False))
