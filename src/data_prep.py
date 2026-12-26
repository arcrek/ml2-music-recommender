"""Unified FMA data integration, cleaning, scaling, and PCA pipeline (DM2 - DM3)."""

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
    ensure_raw_data,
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

PROCESSED_FILES: tuple[str, ...] = (
    "X_std.npy",
    "X_pca.npy",
    "X_minmax.npy",
    "feature_names.json",
    "tracks_meta.parquet",
    "query_indices.json",
)


def _coerce_int_index(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce DataFrame index to unique int64 track IDs."""
    numeric_idx = pd.to_numeric(df.index, errors="coerce")
    valid = numeric_idx.notna()
    cleaned = df.loc[valid].copy()
    cleaned.index = numeric_idx[valid].astype(np.int64)
    cleaned.index.name = "track_id"
    if cleaned.index.has_duplicates:
        cleaned = cleaned.loc[~cleaned.index.duplicated(keep="first")].copy()
    return cleaned


def load_top_genre_lookup(genres_csv: Path) -> dict[int, str]:
    """Map every FMA genre_id to its root top-level genre title from genres.csv."""
    genres_df = _coerce_int_index(pd.read_csv(genres_csv, index_col=0))
    top_ids = pd.to_numeric(genres_df["top_level"], errors="coerce")
    title_by_id = genres_df["title"].fillna("").astype(str).str.strip().to_dict()
    return {
        int(gid): title_by_id[int(top_val)]
        for gid, top_val in top_ids.items()
        if pd.notna(top_val) and title_by_id.get(int(top_val), "")
    }


def parse_track_top_genres(
    raw_genres_val: Any,
    top_lookup: dict[int, str],
    fallback_genre_top: str | None = None,
) -> str:
    """Resolve FMA ('track', 'genres_all') IDs into pipe-joined root genre titles."""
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
    """Load track metadata, multi-label root genres, and native artist-disjoint splits."""
    raw = _coerce_int_index(
        pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    )
    genre_top_clean = raw[("track", "genre_top")].apply(
        lambda v: None if pd.isna(v) or str(v).strip() == "" else str(v).strip()
    )

    if genres_csv is not None and Path(genres_csv).is_file():
        top_lookup = load_top_genre_lookup(Path(genres_csv))
        col_key = (
            ("track", "genres_all")
            if ("track", "genres_all") in raw.columns
            else ("track", "genres")
        )
        genres_top_all = [
            parse_track_top_genres(g_val, top_lookup, fallback_genre_top=g_top)
            for g_val, g_top in zip(raw[col_key].tolist(), genre_top_clean.tolist())
        ]
    else:
        genres_top_all = [g_top or "" for g_top in genre_top_clean.tolist()]

    return pd.DataFrame(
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


def load_echonest_features(echonest_csv: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the 8 EchoNest high-level audio features and raw unclipped tempo (BPM)."""
    raw = _coerce_int_index(
        pd.read_csv(echonest_csv, index_col=0, header=[0, 1, 2], low_memory=False)
    )
    cols = [("echonest", "audio_features", f) for f in ECHONEST_AUDIO_FEATURES]
    echo_df = raw[cols].copy()
    echo_df.columns = [f"echo_{f}" for f in ECHONEST_AUDIO_FEATURES]
    for col in echo_df.columns:
        echo_df[col] = pd.to_numeric(echo_df[col], errors="coerce").astype(np.float64)
    return echo_df, echo_df["echo_tempo"].astype(np.float32)


def load_librosa_mean_std(
    features_csv: Path,
    valid_track_ids: set[int],
) -> pd.DataFrame:
    """Load only mean and std Librosa audio statistics (DM3 basic statistics) for target tracks."""
    header = pd.read_csv(features_csv, index_col=0, header=[0, 1, 2], nrows=0)
    keep_positions = [0]
    col_names: list[str] = []
    for pos, (feat, stat, num) in enumerate(header.columns, start=1):
        if stat in {"mean", "std"}:
            keep_positions.append(pos)
            col_names.append(f"{feat}_{stat}_{num}")

    df = pd.read_csv(
        features_csv,
        header=None,
        skiprows=4,
        usecols=keep_positions,
        low_memory=False,
    )
    raw_ids = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    mask = raw_ids.notna() & raw_ids.isin(valid_track_ids)
    sub = df.loc[mask].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    sub.columns = col_names
    sub.index = raw_ids[mask].astype(np.int64).to_numpy()
    sub.index.name = "track_id"
    if sub.index.has_duplicates:
        sub = sub.loc[~sub.index.duplicated(keep="first")].copy()
    return sub


def clean_and_filter_features(
    df_features: pd.DataFrame,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    corr_threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """DM2 1%-99% outlier clipping -> DM2.5 zero-variance filter -> |r| > 0.95 filter."""
    df = df_features.copy()
    if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
        raise ValueError("Input features contain NaN or Inf values.")

    q_low = df.quantile(clip_quantiles[0])
    q_high = df.quantile(clip_quantiles[1])
    df = df.clip(lower=q_low, upper=q_high, axis=1)

    stds = df.std(axis=0, ddof=0)
    dropped_zero_var = [col for col, val in stds.items() if val <= 0.0]
    if dropped_zero_var:
        df = df.drop(columns=dropped_zero_var)
    if df.shape[1] == 0:
        raise ValueError("All feature columns had zero variance after clipping.")

    cols = list(df.columns)
    corr = np.abs(np.corrcoef(df.to_numpy(dtype=np.float64), rowvar=False))
    dropped_idx: set[int] = set()
    for i in range(len(cols)):
        if i in dropped_idx:
            continue
        for j in range(i + 1, len(cols)):
            if j not in dropped_idx and corr[i, j] > corr_threshold:
                dropped_idx.add(j)

    dropped_high_corr = [cols[j] for j in sorted(dropped_idx)]
    keep_cols = [cols[k] for k in range(len(cols)) if k not in dropped_idx]
    return df[keep_cols].copy(), dropped_zero_var, dropped_high_corr


def build_feature_matrices(
    df_clean: pd.DataFrame,
    seed: int = SEED,
) -> dict[str, Any]:
    """Transform unified features into Z-score (DM2), PCA 90% (DM3), and MinMax [0,1] (DM2)."""
    if "genre_top" in df_clean.columns or "genres_top_all" in df_clean.columns:
        raise ValueError("Genre labels must never appear in feature matrices.")

    raw_64 = df_clean.to_numpy(dtype=np.float64)
    X_std_64 = StandardScaler().fit_transform(raw_64)
    X_std = X_std_64.astype(np.float32)

    pca = PCA(n_components=0.90, svd_solver="full", random_state=seed)
    X_pca = pca.fit_transform(X_std_64).astype(np.float32)

    X_minmax = np.clip(
        MinMaxScaler(feature_range=(0.0, 1.0)).fit_transform(raw_64),
        0.0,
        1.0,
    ).astype(np.float32)

    return {
        "X_std": X_std,
        "X_pca": X_pca,
        "X_minmax": X_minmax,
        "feature_names": list(df_clean.columns),
        "pca_n_components": int(pca.n_components_),
        "pca_variance_ratio": float(np.sum(pca.explained_variance_ratio_)),
    }


def build_metadata_and_splits(
    tracks_aligned: pd.DataFrame,
    raw_tempo: pd.Series,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build canonical tracks_meta table and artist-disjoint validation/test query indices."""
    n_tracks = len(tracks_aligned)
    is_labeled = tracks_aligned["genre_top"].notna().to_numpy(dtype=bool)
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
            "genres_top_all": tracks_aligned["genres_top_all"].fillna("").astype(str).to_numpy(),
            "is_labeled": is_labeled,
            "split": tracks_aligned["split"].fillna("").astype(str).to_numpy(),
        }
    )

    val_queries = (
        tracks_meta.loc[tracks_meta["is_labeled"] & (tracks_meta["split"] == "validation"), "row_idx"]
        .astype(int)
        .tolist()
    )
    test_queries = (
        tracks_meta.loc[tracks_meta["is_labeled"] & (tracks_meta["split"] == "test"), "row_idx"]
        .astype(int)
        .tolist()
    )

    val_artists = set(tracks_meta.loc[val_queries, "artist_id"].tolist())
    test_artists = set(tracks_meta.loc[test_queries, "artist_id"].tolist())
    if val_artists & test_artists:
        raise AssertionError("Validation and test queries share artist_id values.")

    return tracks_meta, {
        "val_queries": val_queries,
        "test_queries": test_queries,
        "seed": int(seed),
    }


def run_data_prep(
    raw_dir: Path = DATA_RAW_DIR,
    out_dir: Path = DATA_PROCESSED_DIR,
    seed: int = SEED,
    zip_path: Path | None = None,
) -> dict[str, Any]:
    """Execute unified 155-feature FMA preprocessing pipeline and write processed artifacts."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ensure_raw_data(raw_dir=raw_path, zip_path=zip_path)

    csv_paths = get_raw_csv_paths(raw_path)
    tracks_df = load_tracks_metadata(csv_paths["tracks.csv"], csv_paths["genres.csv"])
    echo_df, raw_tempo = load_echonest_features(csv_paths["echonest.csv"])
    candidate_ids = set(tracks_df.index) & set(echo_df.index)
    librosa_df = load_librosa_mean_std(csv_paths["features.csv"], candidate_ids)

    common_ids = sorted(candidate_ids & set(librosa_df.index))
    combined = pd.concat([echo_df.loc[common_ids], librosa_df.loc[common_ids]], axis=1)
    df_clean, dropped_zero_var, dropped_high_corr = clean_and_filter_features(combined)

    matrices = build_feature_matrices(df_clean, seed=seed)
    tracks_meta, query_indices = build_metadata_and_splits(
        tracks_df.loc[common_ids], raw_tempo.loc[common_ids], seed=seed
    )

    for name in ("X_std", "X_pca", "X_minmax"):
        np.save(out_path / f"{name}.npy", matrices[name], allow_pickle=False)
    (out_path / "feature_names.json").write_text(
        json.dumps(matrices["feature_names"], indent=2), encoding="utf-8"
    )
    tracks_meta.to_parquet(out_path / "tracks_meta.parquet", engine="pyarrow", index=False)
    (out_path / "query_indices.json").write_text(
        json.dumps(query_indices, indent=2), encoding="utf-8"
    )

    summary = {
        "n_tracks": len(tracks_meta),
        "n_features_raw": combined.shape[1],
        "n_features_clean": df_clean.shape[1],
        "dropped_zero_var": dropped_zero_var,
        "dropped_high_corr": dropped_high_corr,
        "pca_n_components": matrices["pca_n_components"],
        "pca_variance_ratio": matrices["pca_variance_ratio"],
        "n_val_queries": len(query_indices["val_queries"]),
        "n_test_queries": len(query_indices["test_queries"]),
    }
    print(
        f"Data prep complete: {summary['n_tracks']} tracks, "
        f"{summary['n_features_raw']} -> {summary['n_features_clean']} features "
        f"(PCA 90% = {summary['pca_n_components']} comps, {summary['pca_variance_ratio']:.2%})."
    )
    return summary


def load_processed_data(
    processed_dir: Path = DATA_PROCESSED_DIR,
    raw_dir: Path = DATA_RAW_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Load unified processed artifacts, running run_data_prep() automatically if missing."""
    proc_path = Path(processed_dir)
    if not all((proc_path / fname).is_file() for fname in PROCESSED_FILES):
        run_data_prep(raw_dir=raw_dir, out_dir=proc_path, seed=seed)

    queries = json.loads((proc_path / "query_indices.json").read_text(encoding="utf-8"))
    return {
        "X_std": np.load(proc_path / "X_std.npy", allow_pickle=False),
        "X_pca": np.load(proc_path / "X_pca.npy", allow_pickle=False),
        "X_minmax": np.load(proc_path / "X_minmax.npy", allow_pickle=False),
        "feature_names": json.loads(
            (proc_path / "feature_names.json").read_text(encoding="utf-8")
        ),
        "tracks_meta": pd.read_parquet(proc_path / "tracks_meta.parquet"),
        "val_queries": np.asarray(queries["val_queries"], dtype=np.int64),
        "test_queries": np.asarray(queries["test_queries"], dtype=np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified FMA preprocessing pipeline.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--zip-path", type=Path, default=None)
    args = parser.parse_args()
    run_data_prep(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        zip_path=args.zip_path,
    )


if __name__ == "__main__":
    main()
