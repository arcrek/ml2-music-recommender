"""1-Way Clustering music recommenders (K-Means, MiniBatchKMeans, AHC)."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.neighbors import kneighbors_graph

from src.models.base import BaseRecommender, _top_k_cosine_from_normalized


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Return float32 row-wise L2-normalized copy of X, guarding zero-norm rows."""
    X_f32 = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X_f32, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return X_f32 / safe_norms


def _compute_normalized_centroids(
    X_norm: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Compute L2-normalized cluster centroids in X_norm space."""
    n_features = X_norm.shape[1]
    centroids = np.zeros((n_clusters, n_features), dtype=np.float32)
    for cid in range(n_clusters):
        mask = labels == cid
        if np.any(mask):
            mean_vec = X_norm[mask].mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[cid] = mean_vec / norm if norm > 0.0 else mean_vec
    return centroids


def _recommend_single_query_fallback(
    X_norm: np.ndarray,
    cluster_members: dict[int, np.ndarray],
    centroids: np.ndarray,
    q: int,
    q_cluster: int,
    k: int,
    artist_ids: np.ndarray | None,
    exclude_same_artist: bool,
) -> list[int]:
    """Expand from assigned cluster to nearest centroids until k eligible tracks are found."""
    q_vec = X_norm[q]
    q_artist = artist_ids[q] if (exclude_same_artist and artist_ids is not None) else None

    centroid_sims = centroids @ q_vec
    other_clusters = [int(c) for c in np.argsort(-centroid_sims) if int(c) != q_cluster]
    cluster_order = [q_cluster] + other_clusters

    selected: list[int] = []
    for cid in cluster_order:
        members = cluster_members.get(cid)
        if members is None or members.size == 0:
            continue

        mask = members != q
        if q_artist is not None:
            mask &= artist_ids[members] != q_artist

        eligible = members[mask]
        if eligible.size == 0:
            continue

        sims = X_norm[eligible] @ q_vec
        order = np.lexsort((eligible, -sims))
        needed = k - len(selected)
        selected.extend(int(eligible[i]) for i in order[:needed])
        if len(selected) >= k:
            break

    return selected[:k]


def _recommend_within_cluster(
    X_norm: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    query_indices: np.ndarray,
    k: int = 10,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = False,
) -> dict[int, list[int]]:
    """Recommend Top-k tracks within query's cluster using batched cosine search with fallback."""
    if exclude_same_artist and artist_ids is None:
        raise ValueError("artist_ids must be provided when exclude_same_artist=True")

    q_arr = np.asarray(query_indices, dtype=np.int64)
    if q_arr.size == 0:
        return {}

    n_clusters = centroids.shape[0]
    cluster_members: dict[int, np.ndarray] = {
        cid: np.flatnonzero(labels == cid) for cid in range(n_clusters)
    }

    q_clusters = labels[q_arr]
    recommendations: dict[int, list[int]] = {}
    for cid in np.unique(q_clusters):
        cid_int = int(cid)
        q_in_cid = q_arr[q_clusters == cid_int]
        members = cluster_members.get(cid_int, np.empty(0, dtype=np.int64))

        if members.size >= k + 1:
            try:
                batch_recs = _top_k_cosine_from_normalized(
                    Q_norm=X_norm[q_in_cid],
                    C_norm=X_norm[members],
                    cand_indices=members,
                    query_indices=q_in_cid,
                    k=k,
                    artist_ids=artist_ids,
                    exclude_same_artist=exclude_same_artist,
                )
                recommendations.update(batch_recs)
                continue
            except ValueError:
                pass

        for q_raw in q_in_cid:
            q = int(q_raw)
            recommendations[q] = _recommend_single_query_fallback(
                X_norm=X_norm,
                cluster_members=cluster_members,
                centroids=centroids,
                q=q,
                q_cluster=cid_int,
                k=k,
                artist_ids=artist_ids,
                exclude_same_artist=exclude_same_artist,
            )

    return {int(q): recommendations[int(q)] for q in q_arr}


class _BaseOneWayClusteringRecommender(BaseRecommender):
    """Shared fit/get_labels/recommend boilerplate for 1-way clustering recommenders."""

    def __init__(self, n_clusters: int = 16) -> None:
        self.n_clusters = n_clusters
        self.X_norm_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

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
        if self.X_norm_ is None or self.labels_ is None or self.centroids_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        return _recommend_within_cluster(
            X_norm=self.X_norm_,
            labels=self.labels_,
            centroids=self.centroids_,
            query_indices=np.asarray(query_indices, dtype=np.int64),
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )


class KMeansRecommender(_BaseOneWayClusteringRecommender):
    """1-Way K-Means recommender with explicit n_init=10 and L2 normalization option."""

    def __init__(
        self,
        n_clusters: int = 16,
        n_init: int = 10,
        normalize_l2: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(n_clusters=n_clusters)
        self.n_init = n_init
        self.normalize_l2 = normalize_l2
        self.random_state = random_state
        self.model_: KMeans | None = None

    def fit(self, X: np.ndarray) -> "KMeansRecommender":
        X_f32 = np.asarray(X, dtype=np.float32)
        self.X_norm_ = _l2_normalize_rows(X_f32)
        X_fit = self.X_norm_ if self.normalize_l2 else X_f32

        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.labels_ = self.model_.fit_predict(X_fit).astype(np.int32)
        self.centroids_ = _compute_normalized_centroids(
            self.X_norm_, self.labels_, self.n_clusters
        )
        return self


class MiniBatchKMeansRecommender(_BaseOneWayClusteringRecommender):
    """1-Way MiniBatchKMeans recommender for fast clustering."""

    def __init__(
        self,
        n_clusters: int = 16,
        batch_size: int = 1024,
        n_init: int = 10,
        normalize_l2: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(n_clusters=n_clusters)
        self.batch_size = batch_size
        self.n_init = n_init
        self.normalize_l2 = normalize_l2
        self.random_state = random_state
        self.model_: MiniBatchKMeans | None = None

    def fit(self, X: np.ndarray) -> "MiniBatchKMeansRecommender":
        X_f32 = np.asarray(X, dtype=np.float32)
        self.X_norm_ = _l2_normalize_rows(X_f32)
        X_fit = self.X_norm_ if self.normalize_l2 else X_f32

        self.model_ = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=self.batch_size,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.labels_ = self.model_.fit_predict(X_fit).astype(np.int32)
        self.centroids_ = _compute_normalized_centroids(
            self.X_norm_, self.labels_, self.n_clusters
        )
        return self


class AgglomerativeRecommender(_BaseOneWayClusteringRecommender):
    """1-Way Agglomerative Hierarchical Clustering recommender with k-NN connectivity."""

    def __init__(
        self,
        n_clusters: int = 16,
        linkage: str = "ward",
        metric: str = "euclidean",
        n_neighbors_conn: int = 20,
    ) -> None:
        super().__init__(n_clusters=n_clusters)
        self.linkage = linkage
        self.metric = metric
        self.n_neighbors_conn = n_neighbors_conn
        self.model_: AgglomerativeClustering | None = None

    def fit(self, X: np.ndarray) -> "AgglomerativeRecommender":
        X_f32 = np.asarray(X, dtype=np.float32)
        self.X_norm_ = _l2_normalize_rows(X_f32)
        X_fit = self.X_norm_ if self.metric == "cosine" else X_f32

        n_samples = X_fit.shape[0]
        n_neighbors = min(self.n_neighbors_conn, max(1, n_samples - 1))
        connectivity = kneighbors_graph(
            X_fit,
            n_neighbors=n_neighbors,
            metric=self.metric,
            include_self=False,
        )

        self.model_ = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            metric=self.metric,
            linkage=self.linkage,
            connectivity=connectivity,
        )
        self.labels_ = self.model_.fit_predict(X_fit).astype(np.int32)
        self.centroids_ = _compute_normalized_centroids(
            self.X_norm_, self.labels_, self.n_clusters
        )
        return self
