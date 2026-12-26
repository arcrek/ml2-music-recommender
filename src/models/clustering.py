"""1-Way Agglomerative Hierarchical Clustering (AHC) music recommender (DM3 Clustering)."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.models.base import BaseRecommender, l2_normalize_rows, recommend_within_clusters


class AgglomerativeRecommender(BaseRecommender):
    """Bottom-up AHC recommender (Ward linkage on PCA-reduced features, DM3 Slides 13-22)."""

    def __init__(self, n_clusters: int = 12, linkage: str = "ward") -> None:
        if n_clusters <= 0:
            raise ValueError(f"n_clusters must be positive, got {n_clusters}")
        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.model_: AgglomerativeClustering | None = None
        self.X_norm_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> AgglomerativeRecommender:
        X_arr = np.asarray(X, dtype=np.float32)
        self.X_norm_ = l2_normalize_rows(X_arr)
        self.model_ = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage,
        )
        self.labels_ = self.model_.fit_predict(X_arr).astype(np.int32)
        return self

    def get_labels(self) -> np.ndarray | None:
        if self.labels_ is None:
            raise RuntimeError("AgglomerativeRecommender must be fitted first.")
        return self.labels_

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        if self.X_norm_ is None or self.labels_ is None:
            raise RuntimeError("AgglomerativeRecommender must be fitted before recommend().")
        return recommend_within_clusters(
            X_norm=self.X_norm_,
            labels=self.labels_,
            query_indices=query_indices,
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )
