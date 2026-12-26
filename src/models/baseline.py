"""Exact brute-force Cosine KNN baseline recommender (DM2 Data Similarity)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, RESULTS_DIR
from src.data_prep import load_processed_data
from src.models.base import (
    BaseRecommender,
    l2_normalize_rows,
    top_k_cosine_from_normalized,
    validate_recommend_inputs,
)


class CosineKNNBaseline(BaseRecommender):
    """Exact full-catalog Top-k Cosine similarity baseline recommender."""

    def __init__(self, batch_size: int = 512) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.batch_size = int(batch_size)
        self.X_norm_: np.ndarray | None = None
        self.all_indices_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> CosineKNNBaseline:
        self.X_norm_ = l2_normalize_rows(X)
        self.all_indices_ = np.arange(self.X_norm_.shape[0], dtype=np.int64)
        return self

    def get_labels(self) -> np.ndarray | None:
        return None

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        if self.X_norm_ is None or self.all_indices_ is None:
            raise RuntimeError("CosineKNNBaseline must be fitted before recommend().")

        q_idx, k_int = validate_recommend_inputs(
            n_tracks=self.X_norm_.shape[0],
            query_indices=query_indices,
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )
        if q_idx.size == 0:
            return {}

        return top_k_cosine_from_normalized(
            Q_norm=self.X_norm_[q_idx],
            C_norm=self.X_norm_,
            cand_indices=self.all_indices_,
            query_indices=q_idx,
            k=k_int,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
            batch_size=self.batch_size,
        )


def run_baseline_validation(
    processed_dir: Path = DATA_PROCESSED_DIR,
    out_path: Path = RESULTS_DIR / "val_baseline.csv",
) -> pd.DataFrame:
    """Evaluate CosineKNNBaseline on the unified 155-feature X_std validation split."""
    from src.evaluate import EVAL_COLUMNS, evaluate_model

    data = load_processed_data(processed_dir)
    row = evaluate_model(
        model=CosineKNNBaseline(),
        X_fit=data["X_std"],
        X_pca=data["X_pca"],
        tracks_meta=data["tracks_meta"],
        query_indices=data["val_queries"],
        model_name="cosine_knn",
        family="baseline",
        feature_set="std",
    )
    df = pd.DataFrame([row], columns=list(EVAL_COLUMNS))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cosine KNN baseline on validation split.")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "val_baseline.csv")
    args = parser.parse_args()
    df = run_baseline_validation(processed_dir=args.processed_dir, out_path=args.out)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
