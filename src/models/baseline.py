"""Matched-space brute-force Cosine KNN baseline recommender and validation CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, RESULTS_DIR
from src.models.base import (
    BaseRecommender,
    _l2_normalize_rows,
    _top_k_cosine_from_normalized,
    verify_data_manifest,
)


class CosineKNNBaseline(BaseRecommender):
    """Exact brute-force cosine similarity Top-k baseline recommender."""

    def __init__(self, batch_size: int = 256) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.batch_size = int(batch_size)
        self._X_norm: np.ndarray | None = None
        self._all_indices: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> CosineKNNBaseline:
        """Store zero-norm-safe L2-normalized vectors, preserving float64 when supplied."""
        raw = np.asarray(X)
        dtype = np.float64 if raw.dtype == np.float64 else np.float32
        arr = raw.astype(dtype, copy=False)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D matrix, got shape {arr.shape}.")
        self._X_norm = _l2_normalize_rows(arr)
        self._all_indices = np.arange(arr.shape[0], dtype=np.int64)
        return self

    def get_labels(self) -> np.ndarray | None:
        """Baseline does not partition tracks into clusters."""
        return None

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        """Return exact Top-k cosine neighbors over all fitted tracks."""
        if self._X_norm is None or self._all_indices is None:
            raise RuntimeError("CosineKNNBaseline must be fitted before calling recommend().")

        q_idx = np.asarray(query_indices, dtype=np.int64)
        if q_idx.ndim != 1:
            raise ValueError("query_indices must be a 1D array.")
        if len(q_idx) == 0:
            return {}
        if np.any(q_idx < 0) or np.any(q_idx >= self._X_norm.shape[0]):
            raise ValueError(
                f"query_indices must be in [0, {self._X_norm.shape[0]})."
            )

        return _top_k_cosine_from_normalized(
            Q_norm=self._X_norm[q_idx],
            C_norm=self._X_norm,
            cand_indices=self._all_indices,
            query_indices=q_idx,
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
            batch_size=self.batch_size,
        )


def run_baseline_validation(
    processed_dir: Path = DATA_PROCESSED_DIR,
    out_path: Path = RESULTS_DIR / "val_baseline.csv",
    batch_size: int = 256,
) -> pd.DataFrame:
    """Evaluate CosineKNNBaseline on std_full, pca, and bi_minmax using val_queries only."""
    from src.evaluate import EVAL_COLUMNS, evaluate_model

    proc_dir = Path(processed_dir)
    verify_data_manifest(proc_dir)

    X_std_full = np.load(proc_dir / "X_std_full.npy", allow_pickle=False)
    X_pca = np.load(proc_dir / "X_pca.npy", allow_pickle=False)
    X_bi_minmax = np.load(proc_dir / "X_bi_minmax.npy", allow_pickle=False)
    tracks_meta = pd.read_parquet(proc_dir / "tracks_meta.parquet")
    queries = json.loads((proc_dir / "query_indices.json").read_text(encoding="utf-8"))
    val_queries = np.asarray(queries["val_queries"], dtype=np.int64)

    rows = []
    for feature_set, X_space in (
        ("std_full", X_std_full),
        ("pca", X_pca),
        ("bi_minmax", X_bi_minmax),
    ):
        model = CosineKNNBaseline(batch_size=batch_size)
        row = evaluate_model(
            model=model,
            X_fit=X_space,
            X_eval_internal=X_pca,
            X_eval_cosine=X_std_full,
            tracks_meta=tracks_meta,
            query_indices=val_queries,
            model_name="cosine_knn",
            family="baseline",
            feature_set=feature_set,
        )
        rows.append(row)

    df = pd.DataFrame(rows, columns=list(EVAL_COLUMNS))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return df


def main() -> None:
    """CLI entrypoint for matched-space Cosine KNN validation."""
    parser = argparse.ArgumentParser(
        description="Evaluate CosineKNNBaseline across std_full, pca, and bi_minmax on val_queries."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory containing verified processed FMA artifacts.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "val_baseline.csv",
        help="Output CSV path for validation baseline results.",
    )
    args = parser.parse_args()
    df = run_baseline_validation(processed_dir=args.processed_dir, out_path=args.out)
    print(
        df[
            [
                "model",
                "feature_set",
                "genre_precision@10",
                "macro_genre_precision@10",
                "artist_excl_genre_p10",
                "same_artist_rate@10",
                "query_ms_per_track",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
