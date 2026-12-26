"""2-Way Spectral Co-clustering music recommender (DM2 Normalization + DM3 SVD + K-Means)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import SpectralCoclustering

from src.models.base import BaseRecommender, l2_normalize_rows, recommend_within_clusters


def _validate_non_negative_matrix(X: np.ndarray) -> np.ndarray:
    """Validate non-negative 2D matrix for bipartite normalization R^{-1/2} A C^{-1/2}."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Input feature matrix must be a non-empty 2D array.")
    if not np.isfinite(arr).all():
        raise ValueError("Input feature matrix must contain only finite values.")
    if np.any(arr < 0.0):
        raise ValueError("Spectral Co-clustering requires non-negative X.")

    zero_rows = arr.sum(axis=1) == 0.0
    zero_cols = arr.sum(axis=0) == 0.0
    if np.any(zero_rows) or np.any(zero_cols):
        arr = arr.copy()
        arr[zero_rows, :] += 1e-8
        arr[:, zero_cols] += 1e-8
    return arr


class SpectralCoclusteringRecommender(BaseRecommender):
    """Block-diagonal Track x Feature Spectral Co-clustering recommender (SVD + K-Means)."""

    def __init__(
        self,
        n_clusters: int = 12,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        if n_clusters <= 0:
            raise ValueError(f"n_clusters must be positive, got {n_clusters}")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.random_state = int(random_state)
        self.model_: SpectralCoclustering | None = None
        self.X_z_: np.ndarray | None = None
        self.X_norm_: np.ndarray | None = None
        self.row_labels_: np.ndarray | None = None
        self.column_labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> SpectralCoclusteringRecommender:
        X_clean = _validate_non_negative_matrix(X)
        self.model_ = SpectralCoclustering(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        ).fit(X_clean)

        self.row_labels_ = np.asarray(self.model_.row_labels_, dtype=np.int32)
        self.column_labels_ = np.asarray(self.model_.column_labels_, dtype=np.int32)

        # DM2 Standard score (Z-score) for centered Cosine ranking & co-cluster profiling
        mean = X_clean.mean(axis=0)
        std = np.maximum(X_clean.std(axis=0), 1e-8)
        self.X_z_ = (X_clean - mean) / std
        self.X_norm_ = l2_normalize_rows(self.X_z_)
        return self

    def get_labels(self) -> np.ndarray | None:
        if self.row_labels_ is None:
            raise RuntimeError("SpectralCoclusteringRecommender must be fitted first.")
        return self.row_labels_

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        if self.X_norm_ is None or self.row_labels_ is None:
            raise RuntimeError("SpectralCoclusteringRecommender must be fitted before recommend().")
        return recommend_within_clusters(
            X_norm=self.X_norm_,
            labels=self.row_labels_,
            query_indices=query_indices,
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )

    def get_bicluster_profile(
        self,
        b_idx: int,
        feature_names: list[str],
        top_features: int = 8,
    ) -> dict[str, Any]:
        """Summarize co-cluster b_idx via matched column cluster & largest |Z-score| features."""
        if self.X_z_ is None or self.row_labels_ is None or self.column_labels_ is None:
            raise RuntimeError("SpectralCoclusteringRecommender must be fitted first.")
        if not (0 <= b_idx < self.n_clusters):
            raise ValueError(f"b_idx must be in [0, {self.n_clusters}), got {b_idx}.")
        if len(feature_names) != self.X_z_.shape[1] or top_features <= 0:
            raise ValueError("Invalid feature_names length or top_features count.")

        members = np.flatnonzero(self.row_labels_ == b_idx)
        matched_cols = np.flatnonzero(self.column_labels_ == b_idx)
        mean_z = (
            self.X_z_[members].mean(axis=0)
            if members.size > 0
            else np.zeros(self.X_z_.shape[1], dtype=np.float64)
        )
        abs_z = np.abs(mean_z)
        top_idx = np.argsort(-abs_z)[: min(top_features, len(feature_names))]

        return {
            "bicluster_idx": int(b_idx),
            "n_tracks": int(members.size),
            "matched_col_indices": matched_cols.tolist(),
            "top_features": [
                {
                    "feature": str(feature_names[int(i)]),
                    "mean_z": float(mean_z[int(i)]),
                    "abs_z": float(abs_z[int(i)]),
                }
                for i in top_idx
            ],
        }
