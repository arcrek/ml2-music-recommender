"""Unit tests for unified FMA data integration, cleaning, scaling, and PCA (DM2 - DM3)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PROCESSED_DIR, SEED, extract_fma_zip
from src.data_prep import (
    ECHONEST_AUDIO_FEATURES,
    PROCESSED_FILES,
    build_feature_matrices,
    clean_and_filter_features,
    load_processed_data,
    parse_track_top_genres,
)


def test_extract_fma_zip_blocks_zip_slip(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.csv", "x")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        extract_fma_zip(bad_zip, dest_dir=tmp_path / "out", allowlist=("fma_metadata/tracks.csv",))


def test_parse_track_top_genres_resolves_hierarchy_and_fallback() -> None:
    lookup = {15: "Electronic", 42: "Electronic", 10: "Rock"}
    assert parse_track_top_genres("[42, 10, 15]", lookup) == "Electronic|Rock"
    assert parse_track_top_genres("[]", lookup, fallback_genre_top="Folk") == "Folk"


def test_clean_and_filter_features_drops_zero_var_and_high_corr() -> None:
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=120)
    df = pd.DataFrame(
        {
            "echo_energy": base,
            "constant_col": np.ones(120),
            "dup_energy": base * 0.999 + rng.normal(scale=0.005, size=120),
            "independent": rng.normal(size=120),
        }
    )
    cleaned, zero_var, high_corr = clean_and_filter_features(df)
    assert zero_var == ["constant_col"]
    assert high_corr == ["dup_energy"]
    assert list(cleaned.columns) == ["echo_energy", "independent"]


def test_build_feature_matrices_contracts() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame(
        rng.normal(loc=5.0, scale=2.0, size=(100, 12)),
        columns=[f"f_{i}" for i in range(12)],
    )
    out = build_feature_matrices(df, seed=SEED)
    assert out["X_std"].shape == (100, 12)
    assert out["X_minmax"].shape == (100, 12)
    assert float(out["X_minmax"].min()) >= 0.0 and float(out["X_minmax"].max()) <= 1.0
    assert 1 <= out["X_pca"].shape[1] <= 12
    assert out["pca_variance_ratio"] >= 0.90

    df_bad = df.assign(genre_top="Rock")
    with pytest.raises(ValueError, match="Genre labels"):
        build_feature_matrices(df_bad)


def test_processed_fma_cohort_integrity() -> None:
    if not all((DATA_PROCESSED_DIR / f).is_file() for f in PROCESSED_FILES):
        pytest.skip("Processed FMA data not generated yet.")

    bundle = load_processed_data(DATA_PROCESSED_DIR)
    meta = bundle["tracks_meta"]
    assert len(meta) == 13129
    assert int(meta["is_labeled"].sum()) == 9355
    assert int((meta["genres_top_all"].str.len() > 0).sum()) == 13129
    assert int(meta["genre_top"].dropna().nunique()) == 12

    assert bundle["X_std"].shape == (13129, 155)
    assert bundle["X_minmax"].shape == (13129, 155)
    assert bundle["X_pca"].shape == (13129, 55)
    assert bundle["feature_names"][:8] == [f"echo_{f}" for f in ECHONEST_AUDIO_FEATURES]

    val_q, test_q = bundle["val_queries"], bundle["test_queries"]
    assert len(val_q) == 886 and len(test_q) == 849
    assert not (set(meta.iloc[val_q]["artist_id"]) & set(meta.iloc[test_q]["artist_id"]))
