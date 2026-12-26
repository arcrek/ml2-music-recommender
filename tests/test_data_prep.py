"""Unit and data-contract tests for FMA preprocessing pipeline (Test Pass 1)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALLOWLISTED_CSV_MEMBERS,
    DATA_PROCESSED_DIR,
    SEED,
    compute_file_hash,
    extract_fma_zip,
)
from src.data_prep import (
    build_feature_matrices,
    clean_and_prune_features,
    load_librosa_features_chunked,
    order_columns_by_priority,
    scale_minmax_strict_float32,
)


def test_extract_fma_zip_blocks_zip_slip(tmp_path: Path) -> None:
    """Malicious traversal entries must raise ValueError before writing anything."""
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.csv", "evil")
        for member in ALLOWLISTED_CSV_MEMBERS:
            zf.writestr(member, "a,b\n1,2\n")

    dest_dir = tmp_path / "raw_out"
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        extract_fma_zip(bad_zip, dest_dir=dest_dir, verify_sha1=False)

    assert not (tmp_path / "escape.csv").exists()


def test_extract_fma_zip_allowlist_skips_pickle(tmp_path: Path) -> None:
    """Only allowlisted CSV files may be extracted; not_found.pickle must be skipped."""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for member in ALLOWLISTED_CSV_MEMBERS:
            zf.writestr(member, f"id,val\n1,{member}\n")
        zf.writestr("fma_metadata/not_found.pickle", b"pickle-bytes")
        zf.writestr("fma_metadata/extra.txt", "ignore me")

    dest_dir = tmp_path / "raw_out"
    hashes = extract_fma_zip(good_zip, dest_dir=dest_dir, verify_sha1=False)

    assert set(hashes.keys()) == {
        "tracks.csv",
        "genres.csv",
        "echonest.csv",
        "features.csv",
    }
    assert all(len(digest) == 64 for digest in hashes.values())
    assert not (dest_dir / "fma_metadata" / "not_found.pickle").exists()
    assert not (dest_dir / "fma_metadata" / "extra.txt").exists()


def test_extract_fma_zip_sha1_mismatch_raises(tmp_path: Path) -> None:
    """Enabling SHA-1 verification on a mismatched archive must raise ValueError."""
    dummy_zip = tmp_path / "dummy.zip"
    with zipfile.ZipFile(dummy_zip, "w") as zf:
        for member in ALLOWLISTED_CSV_MEMBERS:
            zf.writestr(member, "id,val\n1,2\n")

    with pytest.raises(ValueError, match="SHA-1 mismatch"):
        extract_fma_zip(dummy_zip, dest_dir=tmp_path / "out", verify_sha1=True)


def test_clean_and_prune_drops_post_clip_zero_variance() -> None:
    """Columns that collapse to constant after 1%-99% clipping must be dropped."""
    rng = np.random.default_rng(SEED)
    n_rows = 200
    collapse_col = np.ones(n_rows, dtype=np.float64)
    collapse_col[0] = 0.0
    collapse_col[-1] = 2.0

    df = pd.DataFrame(
        {
            "echo_tempo": rng.normal(120.0, 15.0, size=n_rows),
            "chroma_cqt_max_01": collapse_col,
        }
    )

    df_clean, dropped_zero_var, dropped_high_corr = clean_and_prune_features(df)
    assert "chroma_cqt_max_01" in dropped_zero_var
    assert "chroma_cqt_max_01" not in df_clean.columns
    assert dropped_high_corr == []
    assert (df_clean.std(axis=0, ddof=0) > 0.0).all()


def test_clean_and_prune_priority_preserves_echonest_and_mean_std() -> None:
    """EchoNest and mean/std librosa features must survive over correlated stats."""
    rng = np.random.default_rng(SEED)
    n_rows = 150
    base = rng.normal(100.0, 20.0, size=n_rows)
    df = pd.DataFrame(
        {
            "mfcc_max_01": 2.0 * base + 1.0,
            "mfcc_mean_01": rng.normal(0.0, 1.0, size=n_rows),
            "echo_tempo": base,
        }
    )
    priority_cols = order_columns_by_priority(
        echo_cols=["echo_tempo"],
        librosa_cols=["mfcc_max_01", "mfcc_mean_01"],
    )

    df_clean, dropped_zero_var, dropped_high_corr = clean_and_prune_features(
        df, priority_cols=priority_cols
    )
    assert dropped_zero_var == []
    assert "echo_tempo" in df_clean.columns
    assert "mfcc_mean_01" in df_clean.columns
    assert "mfcc_max_01" in dropped_high_corr
    assert "mfcc_max_01" not in df_clean.columns


def test_clean_and_prune_rejects_nan_or_inf() -> None:
    """Non-finite values in input features must raise ValueError."""
    df_nan = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="NaN or Inf"):
        clean_and_prune_features(df_nan)

    df_inf = pd.DataFrame({"a": [1.0, np.inf, 3.0], "b": [2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="NaN or Inf"):
        clean_and_prune_features(df_inf)


def test_scale_minmax_strict_float32_bounds() -> None:
    """MinMax float32 output must be finite and strictly within [0.0, 1.0]."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(loc=500.0, scale=123.456, size=(250, 10))
    scaled = scale_minmax_strict_float32(X)

    assert scaled.dtype == np.float32
    assert np.isfinite(scaled).all()
    assert float(scaled.min()) >= 0.0
    assert float(scaled.max()) <= 1.0


def test_build_feature_matrices_rejects_genre_top() -> None:
    """Passing a genre_top column into feature matrix construction must raise ValueError."""
    rng = np.random.default_rng(SEED)
    df_clean = pd.DataFrame(
        {
            "echo_tempo": rng.uniform(60, 180, size=20),
            "genre_top": rng.uniform(0, 1, size=20),
        }
    )
    df_echo = pd.DataFrame(
        {f"echo_f{i}": rng.uniform(0, 1, size=20) for i in range(8)}
    )
    with pytest.raises(ValueError, match="genre"):
        build_feature_matrices(df_clean, df_echo, seed=SEED)


def test_load_librosa_features_chunked_skips_sentinel_row(tmp_path: Path) -> None:
    """Chunked loader must skip FMA's non-numeric track_id row and filter target IDs."""
    csv_path = tmp_path / "features.csv"
    csv_path.write_text(
        "\n".join(
            [
                "feature,mfcc,mfcc",
                "statistics,mean,std",
                "number,01,01",
                "track_id,,",
                "2,0.5,1.5",
                "5,2.5,3.5",
                "10,4.5,5.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_librosa_features_chunked(
        csv_path, valid_track_ids={2, 10}, chunksize=2
    )
    assert list(loaded.index) == [2, 10]
    assert list(loaded.columns) == ["mfcc_mean_01", "mfcc_std_01"]
    assert all(dtype == np.float32 for dtype in loaded.dtypes)


def test_all_nine_artifacts_exist_and_match_manifest_sha256() -> None:
    """All 9 processed artifacts must exist and match SHA-256 digests in manifest."""
    expected_files = [
        "X_std_full.npy",
        "X_pca.npy",
        "X_bi_minmax.npy",
        "X_echo_std.npy",
        "X_echo_minmax.npy",
        "feature_names_bi.json",
        "tracks_meta.parquet",
        "query_indices.json",
        "data_manifest.json",
    ]
    for fname in expected_files:
        assert (DATA_PROCESSED_DIR / fname).is_file(), f"Missing artifact: {fname}"

    manifest = json.loads(
        (DATA_PROCESSED_DIR / "data_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["artifacts_sha256"]) == set(expected_files) - {"data_manifest.json"}
    for fname, expected_digest in manifest["artifacts_sha256"].items():
        actual_digest = compute_file_hash(DATA_PROCESSED_DIR / fname, algorithm="sha256")
        assert actual_digest == expected_digest, f"SHA-256 mismatch for {fname}"


@pytest.fixture
def eda_cache(tmp_path: Path):
    # Release the matrix copies immediately, even when pytest retains temp directories.
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        yield Path(directory) / "processed"


def test_eda_cache_validation(eda_cache: Path) -> None:
    notebook = PROJECT_ROOT / "notebooks" / "01_eda_fma.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c["id"] == "validate-cache")
    namespace = {"json": json, "compute_file_hash": compute_file_hash}
    exec("".join(cell["source"]), namespace)
    validate = namespace["read_valid_manifest"]

    cache = eda_cache
    assert validate(cache, SEED) is None
    shutil.copytree(DATA_PROCESSED_DIR, cache)
    manifest = validate(cache, SEED)
    assert manifest is not None
    assert validate(cache, SEED + 1) is None

    path = cache / "data_manifest.json"
    path.write_text("{", encoding="utf-8")
    assert validate(cache, SEED) is None
    hashes = manifest["artifacts_sha256"]
    digest = hashes.pop("X_pca.npy")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert validate(cache, SEED) is None
    hashes["X_pca.npy"] = digest
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert validate(cache, SEED) == manifest

    pca = cache / "X_pca.npy"
    pca.write_bytes(b"truncated")
    assert validate(cache, SEED) is None
    pca.unlink()
    assert validate(cache, SEED) is None


def test_feature_matrix_shapes_dtypes_and_numerical_sanity() -> None:
    """All 5 feature matrices must have 13,129 rows, float32 dtype, finite & non-constant cols."""
    feature_names_bi = json.loads(
        (DATA_PROCESSED_DIR / "feature_names_bi.json").read_text(encoding="utf-8")
    )

    for name in (
        "X_std_full",
        "X_pca",
        "X_bi_minmax",
        "X_echo_std",
        "X_echo_minmax",
    ):
        arr = np.load(DATA_PROCESSED_DIR / f"{name}.npy", allow_pickle=False)
        assert arr.shape[0] == 13129
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert (arr.std(axis=0) > 0.0).all()
        if "echo" in name:
            assert arr.shape[1] == 8
        if name == "X_bi_minmax":
            assert len(feature_names_bi) == arr.shape[1]


def test_minmax_matrices_strictly_in_unit_interval() -> None:
    """Bi-clustering and EchoNest MinMax matrices must stay strictly within [0.0, 1.0]."""
    for name in ("X_bi_minmax", "X_echo_minmax"):
        arr = np.load(DATA_PROCESSED_DIR / f"{name}.npy", allow_pickle=False)
        assert float(arr.min()) >= 0.0
        assert float(arr.max()) <= 1.0


def test_pca_retains_at_least_90_percent_variance() -> None:
    """PCA output must retain >= 90% variance and match manifest component count."""
    manifest = json.loads(
        (DATA_PROCESSED_DIR / "data_manifest.json").read_text(encoding="utf-8")
    )
    X_pca = np.load(DATA_PROCESSED_DIR / "X_pca.npy", allow_pickle=False)

    assert manifest["pca_explained_variance_ratio_sum"] >= 0.90
    assert X_pca.shape[1] == manifest["pca_n_components"]


def test_tracks_meta_canonical_schema_and_counts() -> None:
    """tracks_meta.parquet must follow the canonical 12-column schema and 100% multi-label coverage."""
    meta = pd.read_parquet(DATA_PROCESSED_DIR / "tracks_meta.parquet")
    expected_cols = [
        "row_idx",
        "track_id",
        "title",
        "artist",
        "artist_id",
        "album",
        "listens",
        "tempo",
        "genre_top",
        "genres_top_all",
        "is_labeled",
        "split",
    ]
    assert list(meta.columns) == expected_cols
    assert len(meta) == 13129
    assert (meta["row_idx"].to_numpy() == np.arange(13129)).all()
    assert int(meta["is_labeled"].sum()) == 9355
    assert int((~meta["is_labeled"]).sum()) == 3774
    assert int((meta["genres_top_all"].str.len() > 0).sum()) == 13129
    labeled_sub = meta.loc[meta["is_labeled"]]
    assert (labeled_sub["genres_top_all"] == labeled_sub["genre_top"]).all()
    assert meta["genre_top"].dropna().nunique() == 12
    assert meta["artist_id"].notna().all()
    assert (meta["tempo"] > 0.0).all()


def test_query_indices_native_artist_disjoint_splits() -> None:
    """Validation and test queries must use native artist-disjoint labeled FMA splits."""
    meta = pd.read_parquet(DATA_PROCESSED_DIR / "tracks_meta.parquet")
    queries = json.loads(
        (DATA_PROCESSED_DIR / "query_indices.json").read_text(encoding="utf-8")
    )

    val_q = queries["val_queries"]
    test_q = queries["test_queries"]
    assert queries["seed"] == SEED
    assert len(val_q) == 886
    assert len(test_q) == 849
    assert set(val_q).isdisjoint(set(test_q))

    assert meta.loc[val_q, "is_labeled"].all()
    assert meta.loc[test_q, "is_labeled"].all()
    assert (meta.loc[val_q, "split"] == "validation").all()
    assert (meta.loc[test_q, "split"] == "test").all()

    val_artists = set(meta.loc[val_q, "artist_id"].tolist())
    test_artists = set(meta.loc[test_q, "artist_id"].tolist())
    assert (val_artists & test_artists) == set()


def test_genre_top_never_leaks_into_features() -> None:
    """Target genre_top must never appear in feature names or matrices."""
    feature_names_bi = json.loads(
        (DATA_PROCESSED_DIR / "feature_names_bi.json").read_text(encoding="utf-8")
    )
    meta = pd.read_parquet(DATA_PROCESSED_DIR / "tracks_meta.parquet")

    assert "genre_top" not in feature_names_bi
    assert all("genre" not in col.lower() for col in feature_names_bi)
    assert meta["genre_top"].dropna().nunique() == 12
