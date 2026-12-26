"""Phase 5 contracts: use fixtures and exported results, never rerun the FMA test split."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PROCESSED_DIR, RESULTS_DIR
from src.evaluate import EVAL_COLUMNS
from src.models.baseline import CosineKNNBaseline
from src.phase5_io import INPUT_FILES, LOCK_FILE, OUTPUT_FILES, digest, verify_results
from src.run_final_eval import (
    CapturePredictions,
    check_metrics,
    fixed_cases,
    genre_metrics,
    specifications,
    validate_split,
)


def test_locked_spaces_and_echo_parameters():
    specs = list(specifications(RESULTS_DIR))
    assert len(specs) == 8
    assert [s[2] for s in specs[:3]] == ["std_full", "pca", "bi_minmax"]
    assert [s[2] for s in specs[5:]] == ["echo_std", "echo_std", "echo_minmax"]
    full = {name: params for name, _, _, params in specs[:5]}
    small = {name: params for name, _, _, params in specs[5:]}
    assert small["spectral_coclustering"]["n_clusters"] == 8
    assert small["agglomerative"] == full["agglomerative"]


def test_split_and_fixed_ids():
    meta = pd.DataFrame({
        "row_idx": range(6),
        "artist_id": range(6),
        "track_id": [17, 9, 8, 7, 6, 5],
        "genre_top": ["Folk", "Rock", "Hip-Hop", "Electronic", "Folk", "Rock"],
        "is_labeled": True,
        "split": ["validation"] + ["test"] * 5,
    })
    split = dict(seed=42, val_queries=[0], test_queries=[1, 2, 3, 4, 5])
    queries = validate_split(meta, split)
    assert fixed_cases(meta, queries) == [5, 3, 2, 4]
    with pytest.raises(ValueError, match="native labeled"):
        validate_split(meta, dict(split, test_queries=[0, 1, 2, 3, 4]))
    meta.loc[1, "artist_id"] = 0
    with pytest.raises(ValueError, match="artist overlap"):
        validate_split(meta, split)


def test_per_genre_keeps_denominator_and_multilabel_matching():
    meta = pd.DataFrame({
        "genre_top": ["Rock"] * 5 + ["Pop"] * 3 + [None] * 4,
        "genres_top_all": ["Rock"] * 5 + ["Pop"] * 3 + ["Folk|Rock"] * 2 + [""] * 2,
    })
    preds = {False: {0: list(range(1, 11))}, True: {0: list(range(2, 12))}}
    row = {
        "model": "knn",
        "feature_set": "std_full",
        "genre_precision@10": 0.6,
        "artist_excl_genre_p10": 0.5,
    }
    table = genre_metrics(meta, np.array([0]), preds, row).set_index("genre")
    assert table.loc["Rock", "genre_precision@10"] == pytest.approx(0.6)
    assert table.loc["Rock", "unlabeled_rate@10"] == pytest.approx(0.1)
    assert table.loc["Pop", "n_queries"] == 0
    assert np.isnan(table.loc["Pop", "genre_precision@10"])


def test_duplicate_prediction_pass_is_rejected():
    cap = CapturePredictions(CosineKNNBaseline()).fit(np.eye(12))
    cap.recommend(np.array([0]))
    with pytest.raises(RuntimeError, match="Duplicate"):
        cap.recommend(np.array([0]))


def test_bundle_checksums_portable_and_complete(tmp_path):
    lock = {}
    for kind, files in [("inputs", INPUT_FILES), ("outputs", OUTPUT_FILES)]:
        lock[kind] = {}
        for name in files:
            path = tmp_path / name
            path.write_bytes(b"a\r\nb")
            lock[kind][name] = digest(path)
            if name.endswith((".csv", ".json")):
                path.write_bytes(b"a\nb")
    (tmp_path / LOCK_FILE).write_text(json.dumps(lock))
    verify_results(tmp_path)
    (tmp_path / "bicluster_export.npz").write_bytes(b"a\nb")
    with pytest.raises(ValueError, match="Changed"):
        verify_results(tmp_path)
    lock["outputs"].pop("bicluster_export.npz")
    (tmp_path / LOCK_FILE).write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="Incomplete"):
        verify_results(tmp_path)


def test_saved_tables_reconcile_with_shared_metrics():
    saved = verify_results()
    overall = pd.read_csv(RESULTS_DIR / "test_metrics_overall.csv")
    genres = pd.read_csv(RESULTS_DIR / "test_metrics_by_genre.csv")
    ablation = pd.read_csv(RESULTS_DIR / "ablation_features.csv")
    assert len(overall) == 5 and len(genres) == 60 and len(ablation) == 8
    assert list(overall) == list(EVAL_COLUMNS)
    assert set(overall.model) == {"cosine_knn", "agglomerative", "spectral_coclustering"}
    assert len(saved["runs"]) == 8
    assert np.allclose(overall["unlabeled_rate@10"].to_numpy(), 0.0)
    pd.testing.assert_frame_equal(ablation.iloc[:5, :-1], overall)
    for row in ablation.to_dict("records"):
        check_metrics(row)
    for row in overall.to_dict("records"):
        group = genres[(genres.model == row["model"]) & (genres.feature_set == row["feature_set"])]
        assert group.genre.nunique() == 12 and group.n_queries.sum() == 849
        assert group.n_catalog.sum() == 9355
        for col in ["genre_precision@10", "artist_excl_genre_p10", "unlabeled_rate@10"]:
            assert np.average(group[col], weights=group.n_queries) == pytest.approx(row[col])
        macro = group.loc[group.n_catalog >= 50, "genre_precision@10"].mean()
        assert macro == pytest.approx(row["macro_genre_precision@10"])


def test_saved_cases_and_exports():
    cases = pd.read_csv(RESULTS_DIR / "case_studies.csv")
    keys = ["model", "feature_set", "seed_id", "exclude_same_artist"]
    groups = cases.groupby(keys)
    assert len(groups) == 40 and groups.track_id.nunique().eq(10).all()
    assert groups["rank"].apply(lambda v: list(v) == list(range(1, 11))).all()
    assert not (cases.seed_id == cases.track_id).any()
    assert cases.std_full_cosine.between(-1.00001, 1.00001).all()
    assert cases.bpm.notna().all()
    assert (cases.genres_top_all.str.len() > 0).all()
    with np.load(RESULTS_DIR / "bicluster_export.npz", allow_pickle=False) as z:
        assert z["coclust_row_labels"].shape == (13129,)
        assert z["coclust_col_labels"].shape == (155,)
        assert all(np.isfinite(z[key]).all() for key in z.files)
    profiles = pd.read_csv(RESULTS_DIR / "bicluster_profiles.csv")
    assert len(profiles) == 32 and profiles.row_cluster.nunique() == 4


@pytest.mark.skipif(
    not (DATA_PROCESSED_DIR / "tracks_meta.parquet").exists(),
    reason="Requires the Phase 1 metadata",
)
def test_case_tracks_match_fma_metadata():
    meta = pd.read_parquet(DATA_PROCESSED_DIR / "tracks_meta.parquet").set_index("track_id")
    cases = pd.read_csv(RESULTS_DIR / "case_studies.csv")
    src, dst = meta.loc[cases.seed_id], meta.loc[cases.track_id]
    assert src.split.eq("test").all()
    assert np.allclose(cases.bpm, dst.tempo)
    assert np.allclose(cases.seed_bpm, src.tempo)
    assert not (
        (src.artist_id.to_numpy() == dst.artist_id.to_numpy()) & cases.exclude_same_artist
    ).any()
