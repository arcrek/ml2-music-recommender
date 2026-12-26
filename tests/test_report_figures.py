"""Unit tests for streamlined single-panel Report & Slide figure generator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RESULTS_DIR
from src.phase5_io import verify_results
from src.report_figures import (
    plot_cocluster_heatmap,
    plot_k_sensitivity_1v1,
    plot_test_model_comparison,
)


def test_streamlined_figure_renderers_do_not_mutate_phase5_bundle(tmp_path: Path) -> None:
    overall_df = pd.read_csv(RESULTS_DIR / "test_metrics_overall.csv")
    val_clust = pd.read_csv(RESULTS_DIR / "val_clustering.csv")
    val_bi = pd.read_csv(RESULTS_DIR / "val_biclustering.csv")

    p1 = plot_test_model_comparison(overall_df, tmp_path / "f1.png")
    p2 = plot_k_sensitivity_1v1(val_clust, val_bi, 8, 12, tmp_path / "f2.png")

    rng = np.random.default_rng(42)
    X_syn = rng.uniform(0.05, 0.95, size=(64, 12)).astype(np.float32)
    meta_syn = pd.DataFrame(
        {
            "is_labeled": [True] * 48 + [False] * 16,
            "genre_top": ["Rock"] * 24 + ["Electronic"] * 24 + [None] * 16,
        }
    )
    feat_names = [f"feat_{i}" for i in range(12)]
    p3 = plot_cocluster_heatmap(
        X_bi_minmax=X_syn,
        tracks_meta=meta_syn,
        feature_names_bi=feat_names,
        coclust_params={"n_clusters": 4, "n_init": 3, "random_state": 42},
        out_path=tmp_path / "f3.png",
    )

    for p in (p1, p2, p3):
        assert p.is_file() and p.stat().st_size > 10_000

    # Confirm PR #12 locked Phase 5 manifest checksums remain 100% intact
    verify_results(RESULTS_DIR)
