"""Soft bi-clustering recommender using NMF."""

from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.decomposition import NMF

from src.models.base import BaseRecommender, _l2_normalize_rows
from src.models.clustering import _compute_normalized_centroids, _recommend_within_cluster


def _validate_non_negative_matrix(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Input feature matrix must be a non-empty 2D array.")
    if not np.isfinite(arr).all():
        raise ValueError("Input feature matrix must contain only finite values.")
    if np.any(arr < 0.0):
        raise ValueError("Bi-clustering requires non-negative X")
    zero_rows = arr.sum(axis=1) == 0.0
    zero_cols = arr.sum(axis=0) == 0.0
    if np.any(zero_rows) or np.any(zero_cols):
        arr = arr.copy()
        if np.any(zero_rows):
            arr[zero_rows, :] += np.float32(1e-8)
        if np.any(zero_cols):
            arr[:, zero_cols] += np.float32(1e-8)
    return arr


class NMFSoftBiclusteringRecommender(BaseRecommender):
    """NMF soft bi-clustering recommender (X ~= W @ H)."""

    def __init__(self, n_components: int = 16, alpha_W: float = 0.01, max_iter: int = 300, random_state: int = 42) -> None:
        if n_components <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}")
        self.n_components = n_components
        self.alpha_W = alpha_W
        self.max_iter = max_iter
        self.random_state = random_state
        self.model_: NMF | None = None
        self.W_: np.ndarray | None = None
        self.H_: np.ndarray | None = None
        self.W_norm_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NMFSoftBiclusteringRecommender":
        X_clean = _validate_non_negative_matrix(X)
        init_method = "nndsvda" if self.n_components <= min(X_clean.shape) else "random"
        self.model_ = NMF(
            n_components=self.n_components,
            init=init_method,
            solver="cd",
            beta_loss="frobenius",
            alpha_W=self.alpha_W,
            alpha_H="same",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.W_ = self.model_.fit_transform(X_clean).astype(np.float32, copy=False)
        self.H_ = self.model_.components_.astype(np.float32, copy=False)
        self.W_norm_ = _l2_normalize_rows(self.W_).astype(np.float32, copy=False)
        self.labels_ = np.argmax(self.W_, axis=1).astype(np.int32)
        self.centroids_ = _compute_normalized_centroids(self.W_norm_, self.labels_, self.n_components)
        return self

    def get_labels(self) -> np.ndarray | None:
        if self.labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.labels_

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        if self.W_norm_ is None or self.labels_ is None or self.centroids_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        return _recommend_within_cluster(
            X_norm=self.W_norm_,
            labels=self.labels_,
            centroids=self.centroids_,
            query_indices=np.asarray(query_indices, dtype=np.int64),
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )

    def get_bicluster_profile(
        self,
        b_idx: int,
        feature_names: list[str],
        top_features: int = 8,
        overlap_threshold: float | None = None,
    ) -> dict[str, Any]:
        if self.W_ is None or self.H_ is None or self.labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if b_idx < 0 or b_idx >= self.H_.shape[0]:
            raise ValueError(f"b_idx must be in [0, {self.H_.shape[0]}), got {b_idx}")
        if len(feature_names) != self.H_.shape[1]:
            raise ValueError(f"feature_names length ({len(feature_names)}) must match H_ columns ({self.H_.shape[1]}).")
        if top_features <= 0:
            raise ValueError(f"top_features must be positive, got {top_features}")
        threshold = float(overlap_threshold) if overlap_threshold is not None else 2.0 / float(self.n_components)
        h_row = self.H_[b_idx]
        top_idx = np.argsort(-h_row)[: min(top_features, len(feature_names))]
        top_feat_list = [{"feature": str(feature_names[int(i)]), "weight": float(h_row[int(i)])} for i in top_idx]
        primary_members = np.flatnonzero(self.labels_ == b_idx)
        row_sums = self.W_.sum(axis=1, keepdims=True)
        soft_shares = self.W_[:, b_idx] / np.where(row_sums > 0.0, row_sums, 1.0)[:, 0]
        overlapping_members = np.flatnonzero(soft_shares >= threshold)
        return {
            "bicluster_idx": int(b_idx),
            "n_primary_tracks": int(primary_members.size),
            "n_overlapping_tracks": int(overlapping_members.size),
            "member_indices": primary_members.tolist(),
            "overlapping_member_indices": overlapping_members.tolist(),
            "top_features": top_feat_list,
        }
