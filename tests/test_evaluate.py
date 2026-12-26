"""Unit tests for lecture-aligned 3-layer evaluation harness (DM3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    EVAL_COLUMNS,
    compute_external_metrics,
    compute_internal_metrics,
    evaluate_model,
    load_best_config,
    save_best_config,
    select_best_config,
)
from src.models.baseline import CosineKNNBaseline


def test_dm3_external_metrics_match_slide_worked_example() -> None:
    """Verify Purity, NMI, Rand, and Jaccard on the exact 10-point example from DM3 Slides 48-53."""
    meta = pd.DataFrame(
        {
            "is_labeled": [True] * 10,
            "genre_top": ["B1"] * 4 + ["B2"] * 6,
        }
    )
    labels = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    ext = compute_external_metrics(meta, labels)
    assert ext["purity"] == pytest.approx(0.9)
    assert ext["rand_index"] == pytest.approx(32 / 45)
    assert ext["jaccard"] == pytest.approx(10 / 23)
    assert 0.50 < ext["nmi"] < 0.60


def test_internal_and_evaluate_model_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8)).astype(np.float32)
    labels = np.repeat(np.arange(4), 10)
    inter = compute_internal_metrics(X, labels)
    assert inter["quantization_error"] > 0.0 and np.isfinite(inter["davies_bouldin"])

    meta = pd.DataFrame(
        {
            "row_idx": np.arange(40),
            "artist_id": np.arange(40) % 10,
            "is_labeled": [True] * 30 + [False] * 10,
            "genre_top": (["Rock", "Folk", "Electronic"] * 10) + [None] * 10,
            "genres_top_all": (["Rock", "Folk", "Electronic"] * 10) + ["Rock|Folk"] * 10,
        }
    )
    row, preds = evaluate_model(
        model=CosineKNNBaseline(),
        X_fit=X,
        X_pca=X[:, :4],
        tracks_meta=meta,
        query_indices=np.array([0, 1, 2, 3]),
        model_name="cosine_knn",
        family="baseline",
        feature_set="std",
        return_predictions=True,
    )
    assert tuple(row.keys()) == EVAL_COLUMNS
    assert np.isnan(row["purity"]) and np.isfinite(row["genre_precision@10"])
    assert set(preds.keys()) == {False, True}

    df = pd.DataFrame(
        [
            {"model": "m", "n_clusters": 8, "artist_excl_genre_p10": 0.52, "genre_precision@10": 0.58},
            {"model": "m", "n_clusters": 12, "artist_excl_genre_p10": 0.56, "genre_precision@10": 0.60},
        ]
    )
    best = select_best_config(df)
    assert int(best["n_clusters"]) == 12
    cfg_path = save_best_config(tmp_path / "best.json", {"m": {"n_clusters": 12}})
    assert load_best_config(cfg_path) == {"m": {"n_clusters": 12}}
