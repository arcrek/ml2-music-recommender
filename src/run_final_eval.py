"""Phase 5: one frozen, transductive evaluation on the native FMA test queries.

Run from the project root with python -m src.run_final_eval. No tuning here.
"""
from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from sklearn import config_context
from threadpoolctl import threadpool_info, threadpool_limits

from src.config import DATA_PROCESSED_DIR, RESULTS_DIR, SEED
from src.evaluate import (
    EVAL_COLUMNS,
    _extract_top_genre_sets,
    evaluate_model,
    load_best_config,
)
from src.models.base import BaseRecommender, _l2_normalize_rows, verify_data_manifest
from src.models.baseline import CosineKNNBaseline
from src.models.biclustering import SpectralCoclusteringRecommender
from src.models.clustering import AgglomerativeRecommender
from src.phase5_io import CONFIG_FILES, INPUT_FILES, LOCK_FILE, digest, verify_results

ONE_WAY = {
    "agglomerative": AgglomerativeRecommender,
}
BI = {
    "spectral_coclustering": SpectralCoclusteringRecommender,
}
ECHO_LIMITS = {
    "spectral_coclustering": {"n_clusters": 8},
}


class CapturePredictions(BaseRecommender):
    """Reuse the two dictionaries produced by evaluate_model, even for case studies."""

    def __init__(self, model):
        self.model = model
        self.predictions = {}

    def fit(self, X):
        self.model.fit(X)
        return self

    def get_labels(self):
        return self.model.get_labels()

    def recommend(self, query_indices, k=10, artist_ids=None, exclude_same_artist=False):
        if exclude_same_artist in self.predictions:
            raise RuntimeError("Duplicate prediction pass")
        result = self.model.recommend(
            query_indices, k=k, artist_ids=artist_ids, exclude_same_artist=exclude_same_artist
        )
        self.predictions[exclude_same_artist] = result
        return result


def specifications(results: Path):
    """Freeze model names, feature sets and parameters before reading any test labels."""
    one, bi = [load_best_config(results / name) for name in CONFIG_FILES]
    if one.keys() != ONE_WAY.keys() or bi.keys() != BI.keys():
        raise ValueError("Expected agglomerative and spectral_coclustering in validation configs")
    configs = {**one, **bi}
    for name, cfg in configs.items():
        valid = {"bi_minmax"} if name in BI else {"std_full", "pca"}
        if cfg["feature_set"] not in valid:
            raise ValueError(f"Unexpected input space for {name}")
        if not 0 <= cfg["val_genre_p10"] <= 1 or cfg["val_query_ms"] < 0:
            raise ValueError(f"Invalid validation metrics for {name}")

    for echo in (False, True):
        spaces = ("echo_std",) if echo else ("std_full", "pca", "bi_minmax")
        for space in spaces:
            yield "cosine_knn", "baseline", space, {}
        for name, cfg in configs.items():
            params = cfg["params"].copy()
            space = cfg["feature_set"]
            if echo:
                space = "echo_minmax" if name in BI else "echo_std"
                params.update(ECHO_LIMITS.get(name, {}))
            family = "biclustering" if name in BI else "one_way_clustering"
            yield name, family, space, params


def validate_split(meta, split):
    if split["seed"] != SEED or not np.array_equal(meta.row_idx, np.arange(len(meta))):
        raise ValueError("Invalid seed or metadata order")
    if not meta.track_id.is_unique or not meta.is_labeled.equals(meta.genre_top.notna()):
        raise ValueError("Invalid track or label mapping")
    artists = []
    for name, part in (("val_queries", "validation"), ("test_queries", "test")):
        idx = np.asarray(split[name])
        expected = np.flatnonzero(meta.is_labeled & meta.split.eq(part))
        if idx.dtype.kind not in "iu" or not len(idx) or not np.array_equal(idx, expected):
            raise ValueError(f"{name} must equal native labeled {part} rows")
        artists.append(set(meta.artist_id.iloc[idx]))
    if artists[0] & artists[1]:
        raise ValueError("Validation/test artist overlap")
    return np.asarray(split["test_queries"])


def fixed_cases(meta, queries):
    pool = meta.iloc[queries].sort_values("track_id")
    genres = [
        "Rock",
        "Electronic",
        "Hip-Hop",
        "Classical" if "Classical" in set(pool.genre_top) else "Folk",
    ]
    return [int(pool.loc[pool.genre_top.eq(g), "row_idx"].iloc[0]) for g in genres]


def genre_metrics(meta, queries, predictions, row):
    """Use the same fixed denominator 10 and multi-label top-genre sets as evaluate_predictions."""
    query_genre = meta.genre_top.fillna("").astype(str).to_numpy()
    top_sets = _extract_top_genre_sets(meta)
    has_genres = np.asarray([len(s) > 0 for s in top_sets], dtype=bool)
    support = meta.genre_top.value_counts()
    scores = pd.DataFrame({"genre": query_genre[queries]})
    for excluded, col in [(False, "genre_precision@10"), (True, "artist_excl_genre_p10")]:
        recs = np.array([predictions[excluded][int(q)] for q in queries], dtype=np.int64)
        hit_means = [
            sum(1.0 for r in rec_row if qg in top_sets[int(r)]) / rec_row.size
            for qg, rec_row in zip(query_genre[queries], recs)
        ]
        scores[col] = np.asarray(hit_means, dtype=np.float64)
        if not np.isclose(scores[col].mean(), row[col]):
            raise ValueError(f"Genre scores disagree with shared metric {col}")
        if not excluded:
            scores["unlabeled_rate@10"] = (~has_genres[recs]).mean(axis=1)
    groups = scores.groupby("genre")
    table = groups.mean().reindex(support.index.rename("genre"))
    table["n_queries"] = groups.size().reindex(table.index, fill_value=0)
    table["n_catalog"] = support
    for key in ("model", "feature_set"):
        table[key] = row[key]
    return table.reset_index()


def case_rows(meta, seeds, vectors, predictions, row):
    top_sets = _extract_top_genre_sets(meta)
    has_multi_col = "genres_top_all" in meta.columns
    for q in seeds:
        seed = meta.iloc[q]
        for excluded, preds in predictions.items():
            for rank, idx in enumerate(preds[q], 1):
                track = meta.iloc[idx]
                genres_all_str = (
                    str(track.genres_top_all)
                    if has_multi_col
                    else (str(track.genre_top) if pd.notna(track.genre_top) else "")
                )
                yield {
                    "model": row["model"],
                    "feature_set": row["feature_set"],
                    "seed_id": seed.track_id,
                    "seed_genre": seed.genre_top,
                    "seed_title": seed.title,
                    "seed_artist": seed.artist,
                    "seed_bpm": seed.tempo,
                    "exclude_same_artist": excluded,
                    "rank": rank,
                    "track_id": track.track_id,
                    "title": track.title,
                    "artist": track.artist,
                    "genre": track.genre_top,
                    "genres_top_all": genres_all_str,
                    "genre_match": bool(str(seed.genre_top) in top_sets[idx]),
                    "bpm": track.tempo,
                    "std_full_cosine": float(vectors[q] @ vectors[idx]),
                }


def export_profiles(model, names):
    """Describe the four largest non-empty row co-clusters, independent of labels."""
    ids, sizes = np.unique(model.row_labels_, return_counts=True)
    for cid in ids[np.argsort(-sizes, kind="stable")[:4]]:
        profile = model.get_bicluster_profile(int(cid), names, top_features=8)
        for rank, feature in enumerate(profile["top_features"], 1):
            yield {
                "row_cluster": int(cid),
                "n_tracks": profile["n_tracks"],
                "rank": rank,
                **feature,
            }


def check_metrics(row):
    required = EVAL_COLUMNS[12:] if row["family"] == "baseline" else EVAL_COLUMNS[5:]
    for col in required:
        if not np.isfinite(row[col]):
            raise ValueError(f"{row['model']} / {row['feature_set']}: non-finite {col}")


def run_final_eval(processed=DATA_PROCESSED_DIR, results=RESULTS_DIR):
    processed, results = Path(processed), Path(results)
    manifest = verify_data_manifest(processed)
    specs = list(specifications(results))
    lock = results / LOCK_FILE
    sources = {f: digest(results / f) for f in INPUT_FILES}
    if lock.exists():
        saved = verify_results(results)
        if saved["artifacts"] != manifest["artifacts_sha256"]:
            raise ValueError("Locked results refer to other inputs. Use a separate results directory.")
        print("Verified saved Phase 5 results. No new test queries.")
        return pd.read_csv(results / "test_metrics_overall.csv")

    models = {"cosine_knn": CosineKNNBaseline, **ONE_WAY, **BI}
    meta = pd.read_parquet(processed / "tracks_meta.parquet")
    split = json.loads((processed / "query_indices.json").read_text(encoding="utf-8"))
    queries = validate_split(meta, split)
    if (len(meta), len(queries), len(split["val_queries"]), meta.genre_top.nunique()) != (
        13129,
        849,
        886,
        12,
    ):
        raise ValueError("Unexpected FMA cohort")
    seeds = fixed_cases(meta, queries)
    features = json.loads((processed / "feature_names_bi.json").read_text(encoding="utf-8"))
    matrices = {
        s: np.load(processed / f"X_{s}.npy", allow_pickle=False)
        for s in ("std_full", "pca", "bi_minmax", "echo_std", "echo_minmax")
    }
    for space, x in matrices.items():
        if len(x) != len(meta) or not np.isfinite(x).all():
            raise ValueError(f"Invalid matrix {space}")
        if space.startswith("echo") and x.shape[1] != 8:
            raise ValueError("Expected eight EchoNest features")
        if space.endswith("minmax") and (x.min() < 0 or x.max() > 1):
            raise ValueError(f"Invalid input range: {space}")
    vectors = _l2_normalize_rows(matrices["std_full"])
    rows, cases, genres, profiles, arrays = [], [], [], [], {}
    log = {
        "inputs": sources,
        "artifacts": manifest["artifacts_sha256"],
        "seed": SEED,
        "queries": len(queries),
        "case_track_ids": meta.track_id.iloc[seeds].tolist(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "runs": [],
    }
    with config_context(working_memory=128), threadpool_limits(limits=1):
        log["threadpools"] = [
            {k: info[k] for k in ("internal_api", "num_threads", "version")}
            for info in threadpool_info()
        ]
        for name, family, space, params in specs:
            print(f"Evaluating {name} on {space}", flush=True)
            model = models[name](**params)
            capture = CapturePredictions(model)
            k = params.get("n_clusters")
            columns = params.get("n_col_clusters", k) if family == "biclustering" else None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                row = evaluate_model(
                    model=capture,
                    X_fit=matrices[space],
                    X_eval_internal=matrices["pca"],
                    X_eval_cosine=matrices["std_full"],
                    tracks_meta=meta,
                    query_indices=queries,
                    model_name=name,
                    family=family,
                    feature_set=space,
                    n_clusters=k,
                    n_col_clusters=columns,
                )
            check_metrics(row)
            rows.append(row)
            messages = sorted({str(w.message) for w in caught})
            log["runs"].append(
                {"model": name, "space": space, "params": params, "warnings": messages}
            )
            for message in messages:
                print("Warning:", message)
            if space.startswith("echo"):
                continue
            genres.append(genre_metrics(meta, queries, capture.predictions, row))
            cases.extend(case_rows(meta, seeds, vectors, capture.predictions, row))
            if name == "spectral_coclustering":
                arrays.update(
                    coclust_row_labels=model.row_labels_,
                    coclust_col_labels=model.column_labels_,
                )
                profiles.extend(export_profiles(model, features))

    all_rows = pd.DataFrame(rows, columns=EVAL_COLUMNS)
    echo = all_rows.feature_set.str.startswith("echo")
    overall = all_rows.loc[~echo].copy()
    ablation = all_rows.assign(input_group=np.where(echo, "EchoNest-8", "EchoNest+Librosa"))
    exports = {
        "test_metrics_overall.csv": overall,
        "test_metrics_by_genre.csv": pd.concat(genres, ignore_index=True),
        "ablation_features.csv": ablation,
        "case_studies.csv": pd.DataFrame(cases),
        "bicluster_profiles.csv": pd.DataFrame(profiles),
    }
    if len(overall) != 5 or echo.sum() != 3 or len(cases) != 400 or len(profiles) != 32:
        raise ValueError("Incomplete evaluation")
    if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid bicluster arrays")
    with TemporaryDirectory(dir=results) as tmp:
        stage = Path(tmp)
        for filename, frame in exports.items():
            frame.to_csv(stage / filename, index=False)
        np.savez_compressed(stage / "bicluster_export.npz", **arrays)
        log["outputs"] = {p.name: digest(p) for p in sorted(stage.iterdir())}
        (stage / LOCK_FILE).write_text(json.dumps(log, indent=2), encoding="utf-8")
        for filename in [*log["outputs"], LOCK_FILE]:
            (stage / filename).replace(results / filename)
    return overall


if __name__ == "__main__":
    print(run_final_eval().to_string(index=False))
