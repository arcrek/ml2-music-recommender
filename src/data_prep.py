"""Deterministic FMA data integration, cleaning, scaling, PCA, and split pipeline."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    SEED,
    colab_bootstrap,
    compute_file_hash,
    get_raw_csv_paths,
)

ECHONEST_AUDIO_FEATURES: tuple[str, ...] = (
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "speechiness",
    "tempo",
    "valence",
)


def is_librosa_mean_or_std(col_name: str) -> bool:
    """Return True if a librosa feature name represents a mean or std statistic."""
    if col_name.startswith("echo_"):
        return False
    parts = col_name.rsplit("_", 2)
    return len(parts) == 3 and parts[1] in {"mean", "std"}


def order_columns_by_priority(
    echo_cols: list[str],
    librosa_cols: list[str],
) -> list[str]:
    """Order columns so EchoNest and mean/std librosa features survive pruning first."""
    mean_std_cols = [c for c in librosa_cols if is_librosa_mean_or_std(c)]
    other_cols = [c for c in librosa_cols if not is_librosa_mean_or_std(c)]
    return list(echo_cols) + mean_std_cols + other_cols


def _coerce_int_index(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce index to unique int64 track IDs, dropping non-numeric sentinel rows."""
    numeric_idx = pd.to_numeric(df.index, errors="coerce")
    valid_mask = numeric_idx.notna()
    cleaned = df.loc[valid_mask].copy()
    cleaned.index = numeric_idx[valid_mask].astype(np.int64)
    cleaned.index.name = "track_id"
    if cleaned.index.has_duplicates:
        cleaned = cleaned.loc[~cleaned.index.duplicated(keep="first")].copy()
    return cleaned


def load_top_genre_lookup(genres_csv: Path) -> dict[int, str]:
    """Map every FMA genre_id to its canonical top-level genre title from genres.csv."""
    genres_df = pd.read_csv(genres_csv, index_col=0)
    genres_df = _coerce_int_index(genres_df)
    top_ids = pd.to_numeric(genres_df["top_level"], errors="coerce")
    titles = genres_df["title"].fillna("").astype(str).str.strip()
    title_by_id = titles.to_dict()

    lookup: dict[int, str] = {}
    for gid, top_val in top_ids.items():
        if pd.notna(top_val):
            top_title = title_by_id.get(int(top_val), "")
            if top_title:
                lookup[int(gid)] = top_title
    return lookup


def parse_track_top_genres(
    raw_genres_val: Any,
    top_lookup: dict[int, str],
    fallback_genre_top: str | None = None,
) -> str:
    """Resolve FMA ('track', 'genres_all') ID list into sorted pipe-joined top-level titles."""
    resolved: set[str] = set()
    if raw_genres_val is not None and not pd.isna(raw_genres_val):
        text = str(raw_genres_val).strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                raw_ids = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                raw_ids = []
            if isinstance(raw_ids, list):
                for item in raw_ids:
                    try:
                        gid = int(item)
                      
                    except (TypeError, ValueError):
                        continue
                    if gid in top_lookup:
                        resolved.add(top_lookup[gid])
    if not resolved and fallback_genre_top:
        resolved.add(str(fallback_genre_top).strip())
    return "|".join(sorted(resolved))


def load_tracks_metadata(
    tracks_csv: Path,
    genres_csv: Path | None = None,
) -> pd.DataFrame:
    """Load canonical track metadata, multi-label top genres, and native artist-grouped splits."""
    raw = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    raw = _coerce_int_index(raw)

    genre_top_clean = raw[("track", "genre_top")].apply(
        lambda val: None
        if pd.isna(val) or str(val).strip() == ""
        else str(val).strip()
    )

    if genres_csv is not None and Path(genres_csv).is_file():
        top_lookup = load_top_genre_lookup(Path(genres_csv))
        raw_genres_col = (
            raw[("track", "genres_all")]
            if ("track", "genres_all") in raw.columns
            else raw[("track", "genres")]
        )
        genres_top_all = [
            parse_track_top_genres(g_val, top_lookup, fallback_genre_top=g_top)
            for g_val, g_top in zip(raw_genres_col.tolist(), genre_top_clean.tolist())
        ]
    else:
        genres_top_all = [g_top or "" for g_top in genre_top_clean.tolist()]

    meta = pd.DataFrame(
        {
            "title": raw[("track", "title")],
            "artist": raw[("artist", "name")],
            "artist_id": pd.to_numeric(raw[("artist", "id")], errors="coerce"),
            "album": raw[("album", "title")],
            "listens": pd.to_numeric(raw[("track", "listens")], errors="coerce"),
            "genre_top": genre_top_clean,
            "genres_top_all": genres_top_all,
            "split": raw[("set", "split")],
        },
        index=raw.index,
    )
    return meta


def load_echonest_features(echonest_csv: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the 8 EchoNest audio features plus unclipped raw tempo (BPM)."""
    raw = pd.read_csv(echonest_csv, index_col=0, header=[0, 1, 2], low_memory=False)
    raw = _coerce_int_index(raw)

    selected_cols = [("echonest", "audio_features", feat) for feat in ECHONEST_AUDIO_FEATURES]
    echo_df = raw[selected_cols].copy()
    echo_df.columns = [f"echo_{feat}" for feat in ECHONEST_AUDIO_FEATURES]
    for col in echo_df.columns:
        echo_df[col] = pd.to_numeric(echo_df[col], errors="coerce").astype(np.float64)

    raw_tempo = echo_df["echo_tempo"].astype(np.float32)
    return echo_df, raw_tempo


def load_librosa_features_chunked(
    features_csv: Path,
    valid_track_ids: set[int],
    chunksize: int = 20000,
) -> pd.DataFrame:
    """Stream features.csv in chunks, keeping only target track IDs in float32."""
    header_df = pd.read_csv(features_csv, index_col=0, header=[0, 1, 2], nrows=0)
    col_names = [f"{feat}_{stat}_{num}" for feat, stat, num in header_df.columns]

    filtered_chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        features_csv,
        header=None,
        skiprows=3,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in reader:
        raw_ids = pd.to_numeric(chunk.iloc[:, 0], errors="coerce")
        numeric_mask = raw_ids.notna()
        if not numeric_mask.any():
            continue

        int_ids = raw_ids[numeric_mask].astype(np.int64)
        in_intersection = int_ids.isin(valid_track_ids)
        if not in_intersection.any():
            continue

        sub = chunk.loc[numeric_mask].loc[in_intersection].iloc[:, 1:].copy()
        sub = sub.apply(pd.to_numeric, errors="coerce").astype(np.float32)
        sub.columns = col_names
        sub.index = int_ids[in_intersection].to_numpy(dtype=np.int64)
        sub.index.name = "track_id"
        filtered_chunks.append(sub)

    if not filtered_chunks:
        raise ValueError(f"No matching track IDs found in {features_csv}")

    result = pd.concat(filtered_chunks, axis=0)
    if result.index.has_duplicates:
        result = result.loc[~result.index.duplicated(keep="first")].copy()
    return result


def clean_and_prune_features(
    df_features: pd.DataFrame,
    priority_cols: list[str] | None = None,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    corr_threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply 1%-99% clipping, then drop std==0 columns, then drop |r|>corr_threshold."""
    if priority_cols is not None:
        df = df_features[priority_cols].copy()
    else:
        df = df_features.copy()

    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Input features contain NaN or Inf values.")

    # Step A: 1%-99% quantile clip per column
    q_low = df.quantile(clip_quantiles[0])
    q_high = df.quantile(clip_quantiles[1])
    df = df.clip(lower=q_low, upper=q_high, axis=1)

    # Step B: Drop ALL zero-variance columns AFTER clipping
    stds = df.std(axis=0, ddof=0)
    dropped_zero_var = [col for col, std_val in stds.items() if std_val <= 0.0]
    if dropped_zero_var:
        df = df.drop(columns=dropped_zero_var)

    if df.shape[1] == 0:
        raise ValueError("All feature columns had zero variance after clipping.")
    if not (df.std(axis=0, ddof=0) > 0.0).all():
        raise AssertionError("Zero-variance columns remain after filtering.")

    # Step C: Greedy upper-triangle correlation pruning respecting priority order
    cols = list(df.columns)
    corr_matrix = np.abs(np.corrcoef(df.to_numpy(dtype=np.float64), rowvar=False))
    n_cols = len(cols)
    dropped_idx: set[int] = set()
    for i in range(n_cols):
        if i in dropped_idx:
            continue
        for j in range(i + 1, n_cols):
            if j not in dropped_idx and corr_matrix[i, j] > corr_threshold:
                dropped_idx.add(j)

    dropped_high_corr = [cols[j] for j in sorted(dropped_idx)]
    keep_cols = [cols[k] for k in range(n_cols) if k not in dropped_idx]
    df_clean = df[keep_cols].copy()
    return df_clean, dropped_zero_var, dropped_high_corr


def scale_minmax_strict_float32(X: np.ndarray) -> np.ndarray:
    """Scale features to [0, 1] and clamp float32 rounding strictly inside [0.0, 1.0]."""
    scaled = MinMaxScaler(feature_range=(0.0, 1.0)).fit_transform(
        np.asarray(X, dtype=np.float64)
    )
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def build_feature_matrices(
    df_clean: pd.DataFrame,
    df_echo_raw: pd.DataFrame,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate standardized, PCA, bi-clustering, and EchoNest-8 matrices."""
    if "genre_top" in df_clean.columns or "genres_top_all" in df_clean.columns:
        raise ValueError("Target genre labels must never appear in feature matrices.")

    X_std_full_64 = StandardScaler().fit_transform(df_clean.to_numpy(dtype=np.float64))
    X_std_full = X_std_full_64.astype(np.float32)

    pca = PCA(n_components=0.90, svd_solver="full", random_state=seed)
    X_pca = pca.fit_transform(X_std_full_64).astype(np.float32)

    feature_names_bi = [
        col
        for col in df_clean.columns
        if col.startswith("echo_") or is_librosa_mean_or_std(col)
    ]
    X_bi_minmax = scale_minmax_strict_float32(
        df_clean[feature_names_bi].to_numpy(dtype=np.float64)
    )

    q_low = df_echo_raw.quantile(0.01)
    q_high = df_echo_raw.quantile(0.99)
    echo_clipped = df_echo_raw.clip(lower=q_low, upper=q_high, axis=1).to_numpy(
        dtype=np.float64
    )
    X_echo_std = StandardScaler().fit_transform(echo_clipped).astype(np.float32)
    X_echo_minmax = scale_minmax_strict_float32(echo_clipped)

    return {
        "X_std_full": X_std_full,
        "X_pca": X_pca,
        "X_bi_minmax": X_bi_minmax,
        "X_echo_std": X_echo_std,
        "X_echo_minmax": X_echo_minmax,
        "feature_names_bi": feature_names_bi,
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_ratio_sum": float(
            np.sum(pca.explained_variance_ratio_)
        ),
    }


def build_metadata_and_splits(
    tracks_aligned: pd.DataFrame,
    raw_tempo: pd.Series,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create canonical tracks_meta DataFrame and artist-disjoint query_indices."""
    n_tracks = len(tracks_aligned)
    is_labeled = tracks_aligned["genre_top"].notna().to_numpy(dtype=bool)

    if "genres_top_all" in tracks_aligned.columns:
        genres_top_all_arr = (
            tracks_aligned["genres_top_all"].fillna("").astype(str).to_numpy()
        )
    else:
        genres_top_all_arr = (
            tracks_aligned["genre_top"].fillna("").astype(str).to_numpy()
        )

    tracks_meta = pd.DataFrame(
        {
            "row_idx": np.arange(n_tracks, dtype=np.int32),
            "track_id": tracks_aligned.index.to_numpy(dtype=np.int64),
            "title": tracks_aligned["title"].fillna("").astype(str).to_numpy(),
            "artist": tracks_aligned["artist"].fillna("").astype(str).to_numpy(),
            "artist_id": tracks_aligned["artist_id"].to_numpy(dtype=np.int64),
            "album": tracks_aligned["album"].fillna("").astype(str).to_numpy(),
            "listens": tracks_aligned["listens"].fillna(0).to_numpy(dtype=np.int64),
            "tempo": raw_tempo.loc[tracks_aligned.index].to_numpy(dtype=np.float32),
            "genre_top": tracks_aligned["genre_top"].to_numpy(dtype=object),
            "genres_top_all": genres_top_all_arr,
            "is_labeled": is_labeled,
            "split": tracks_aligned["split"].fillna("").astype(str).to_numpy(),
        }
    )

    val_queries = (
        tracks_meta.loc[
            tracks_meta["is_labeled"] & (tracks_meta["split"] == "validation"),
            "row_idx",
        ]
        .astype(int)
        .tolist()
    )
    test_queries = (
        tracks_meta.loc[
            tracks_meta["is_labeled"] & (tracks_meta["split"] == "test"),
            "row_idx",
        ]
        .astype(int)
        .tolist()
    )

    if set(val_queries) & set(test_queries):
        raise AssertionError("val_queries and test_queries must be disjoint.")

    val_artists = set(tracks_meta.loc[val_queries, "artist_id"].tolist())
    test_artists = set(tracks_meta.loc[test_queries, "artist_id"].tolist())
    if val_artists & test_artists:
        raise AssertionError(
            "Validation and test queries share artist_id values; split is not artist-disjoint."
        )

    query_indices = {
        "val_queries": val_queries,
        "test_queries": test_queries,
        "seed": int(seed),
    }
    return tracks_meta, query_indices


def run_data_prep(
    raw_dir: Path = DATA_RAW_DIR,
    out_dir: Path = DATA_PROCESSED_DIR,
    seed: int = SEED,
    zip_path: Path | None = None,
    skip_download: bool = False,
) -> dict[str, Any]:
    """Run the full deterministic FMA preprocessing pipeline and save all 9 artifacts."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        colab_bootstrap(zip_path=zip_path, raw_dir=raw_path)

    csv_paths = get_raw_csv_paths(raw_path)
    for name, path in csv_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw CSV '{name}' at {path}")

    raw_csv_sha256 = {
        name: compute_file_hash(path, algorithm="sha256")
        for name, path in csv_paths.items()
    }

    tracks_df = load_tracks_metadata(
        csv_paths["tracks.csv"], genres_csv=csv_paths["genres.csv"]
    )
    echo_df, raw_tempo = load_echonest_features(csv_paths["echonest.csv"])
    candidate_ids = set(tracks_df.index.tolist()) & set(echo_df.index.tolist())
    librosa_df = load_librosa_features_chunked(
        csv_paths["features.csv"], valid_track_ids=candidate_ids
    )

    common_ids = sorted(candidate_ids & set(librosa_df.index.tolist()))
    if len(common_ids) != 13129:
        raise AssertionError(
            f"Expected 13129 tracks in 3-way intersection, got {len(common_ids)}"
        )
    if librosa_df.shape[1] != 518:
        raise AssertionError(
            f"Expected 518 librosa columns, got {librosa_df.shape[1]}"
        )

    tracks_aligned = tracks_df.loc[common_ids]
    echo_aligned = echo_df.loc[common_ids]
    librosa_aligned = librosa_df.loc[common_ids]
    raw_tempo_aligned = raw_tempo.loc[common_ids]

    combined_raw = pd.concat([echo_aligned, librosa_aligned], axis=1)
    priority_cols = order_columns_by_priority(
        list(echo_aligned.columns), list(librosa_aligned.columns)
    )
    df_clean, dropped_zero_var, dropped_high_corr = clean_and_prune_features(
        combined_raw, priority_cols=priority_cols
    )

    matrices = build_feature_matrices(df_clean, echo_aligned, seed=seed)
    tracks_meta, query_indices = build_metadata_and_splits(
        tracks_aligned, raw_tempo_aligned, seed=seed
    )

    n_tracks = int(len(tracks_meta))
    n_labeled = int(tracks_meta["is_labeled"].sum())
    n_unlabeled = n_tracks - n_labeled
    n_multilabel_covered = int((tracks_meta["genres_top_all"].str.len() > 0).sum())
    n_genres = int(tracks_meta["genre_top"].dropna().nunique())
    if (
        n_labeled != 9355
        or n_unlabeled != 3774
        or n_multilabel_covered != 13129
        or n_genres != 12
    ):
        raise AssertionError(
            f"Unexpected label distribution: labeled={n_labeled}, unlabeled={n_unlabeled}, "
            f"multilabel_covered={n_multilabel_covered}, genres={n_genres}"
        )
    if len(query_indices["val_queries"]) != 886 or len(query_indices["test_queries"]) != 849:
        raise AssertionError(
            f"Unexpected split sizes: val={len(query_indices['val_queries'])}, test={len(query_indices['test_queries'])}"
        )

    artifact_paths: dict[str, Path] = {}
    for arr_name in (
        "X_std_full",
        "X_pca",
        "X_bi_minmax",
        "X_echo_std",
        "X_echo_minmax",
    ):
        target = out_path / f"{arr_name}.npy"
        np.save(target, matrices[arr_name], allow_pickle=False)
        artifact_paths[target.name] = target

    bi_names_path = out_path / "feature_names_bi.json"
    bi_names_path.write_text(
        json.dumps(matrices["feature_names_bi"], indent=2), encoding="utf-8"
    )
    artifact_paths[bi_names_path.name] = bi_names_path

    meta_path = out_path / "tracks_meta.parquet"
    tracks_meta.to_parquet(meta_path, engine="pyarrow", index=False)
    artifact_paths[meta_path.name] = meta_path

    queries_path = out_path / "query_indices.json"
    queries_path.write_text(json.dumps(query_indices, indent=2), encoding="utf-8")
    artifact_paths[queries_path.name] = queries_path

    artifacts_sha256 = {
        name: compute_file_hash(path, algorithm="sha256")
        for name, path in artifact_paths.items()
    }

    manifest: dict[str, Any] = {
        "seed": int(seed),
        "n_tracks": n_tracks,
        "n_labeled": n_labeled,
        "n_unlabeled": n_unlabeled,
        "n_multilabel_covered": n_multilabel_covered,
        "n_val_queries": len(query_indices["val_queries"]),
        "n_test_queries": len(query_indices["test_queries"]),
        "n_genres": n_genres,
        "pca_n_components": matrices["pca_n_components"],
        "pca_explained_variance_ratio_sum": matrices[
            "pca_explained_variance_ratio_sum"
        ],
        "dropped_zero_var_cols": dropped_zero_var,
        "dropped_high_corr_cols": dropped_high_corr,
        "shapes": {
            name: list(matrices[name].shape)
            for name in (
                "X_std_full",
                "X_pca",
                "X_bi_minmax",
                "X_echo_std",
                "X_echo_minmax",
            )
        },
        "raw_csv_sha256": raw_csv_sha256,
        "artifacts_sha256": artifacts_sha256,
    }

    manifest_path = out_path / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Data prep complete: {n_tracks} tracks ({n_labeled} labeled, {n_unlabeled} unlabeled), "
        f"dropped {len(dropped_zero_var)} zero-var & {len(dropped_high_corr)} high-corr cols, "
        f"PCA={matrices['pca_n_components']} comps ({matrices['pca_explained_variance_ratio_sum']:.4f} var)."
    )
    return manifest


def main() -> None:
    """CLI entrypoint for deterministic FMA preprocessing."""
    parser = argparse.ArgumentParser(
        description="Build deterministic FMA feature matrices, metadata, and manifest."
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for PCA.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Directory containing extracted fma_metadata CSVs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Output directory for processed artifacts.",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional local path to fma_metadata.zip.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip colab_bootstrap() and require raw CSVs to already exist.",
    )
    args = parser.parse_args()
    run_data_prep(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        zip_path=args.zip_path,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
