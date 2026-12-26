"""Tests for unified test evaluation tables, case studies, and 300-DPI figure renderers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR
from src.evaluate import EVAL_COLUMNS
from src.figures import (
    FIGURE_FILES,
    plot_ablation_and_genres,
    plot_ahc_dendrogram,
    plot_cocluster_heatmap,
    plot_k_sensitivity,
    plot_test_model_comparison,
)


def test_exported_test_tables_schema_and_consistency() -> None:
    overall = pd.read_csv(RESULTS_DIR / "test_metrics_overall.csv")
    ablation = pd.read_csv(RESULTS_DIR / "ablation_features.csv")
    by_genre = pd.read_csv(RESULTS_DIR / "test_metrics_by_genre.csv")
    cases = pd.read_csv(RESULTS_DIR / "case_studies.csv")
    profiles = pd.read_csv(RESULTS_DIR / "bicluster_profiles.csv")

    assert tuple(overall.columns) == EVAL_COLUMNS
    assert list(overall["model"]) == ["cosine_knn", "agglomerative", "spectral_coclustering"]
    assert len(ablation) == 6
    assert len(by_genre) == 36
    assert len(cases) == 240
    assert len(profiles) == 32

    clust_rows = overall[overall["family"] != "baseline"]
    assert np.isfinite(clust_rows.select_dtypes(include="number").to_numpy()).all()
    assert not (cases["seed_id"] == cases["track_id"]).any()

    for model_name, grp in by_genre.groupby("model"):
        weighted_p10 = np.average(grp["genre_precision@10"], weights=grp["n_queries"])
        overall_p10 = float(overall.loc[overall["model"] == model_name, "genre_precision@10"].iloc[0])
        assert np.isclose(weighted_p10, overall_p10)


def test_figure_renderers_produce_non_empty_pngs(tmp_path: Path) -> None:
    overall = pd.read_csv(RESULTS_DIR / "test_metrics_overall.csv")
    val_clust = pd.read_csv(RESULTS_DIR / "val_clustering.csv")
    val_bi = pd.read_csv(RESULTS_DIR / "val_biclustering.csv")
    ablation = pd.read_csv(RESULTS_DIR / "ablation_features.csv")
    by_genre = pd.read_csv(RESULTS_DIR / "test_metrics_by_genre.csv")

    p1 = plot_test_model_comparison(overall, tmp_path / "f1.png")
    p2 = plot_k_sensitivity(val_clust, val_bi, 12, 12, tmp_path / "f2.png")
    p4 = plot_ablation_and_genres(ablation, by_genre, tmp_path / "f4.png")

    rng = np.random.default_rng(42)
    X_syn = rng.uniform(0.05, 0.95, size=(60, 12)).astype(np.float32)
    meta_syn = pd.DataFrame(
        {
            "is_labeled": [True] * 60,
            "genre_top": (["Rock", "Electronic", "Folk", "Hip-Hop"] * 15),
        }
    )
    p3 = plot_cocluster_heatmap(
        X_syn,
        meta_syn,
        [f"feat_{i}" for i in range(12)],
        {"n_clusters": 4, "n_init": 5, "random_state": 42},
        tmp_path / "f3.png",
    )
    p5 = plot_ahc_dendrogram(
        X_syn,
        meta_syn,
        {"n_clusters": 4, "linkage": "ward"},
        tmp_path / "f5.png",
    )

    assert len(FIGURE_FILES) == 5
    for path in (p1, p2, p3, p4, p5):
        assert path.is_file() and path.stat().st_size > 10_000


def test_figure_labels_contain_no_lecture_denotations() -> None:
    lecture_tag_re = re.compile(r"\b(?:DM\s*\d(?:\.\d)?|TD\s*\d|Slide\s*\d)\b", re.IGNORECASE)
    fig_src = (PROJECT_ROOT / "src" / "figures.py").read_text(encoding="utf-8")
    assert not lecture_tag_re.search(fig_src)

    for nb_path in sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                code_text = "".join(cell.get("source", []))
                assert not lecture_tag_re.search(code_text), (
                    f"Lecture tag found in {nb_path.name} code cell {idx}"
                )
