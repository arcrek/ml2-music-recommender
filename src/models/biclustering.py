"""Bi-clustering music recommenders (SpectralBiclustering, SpectralCoclustering, Soft NMF)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import SpectralBiclustering, SpectralCoclustering
from sklearn.decomposition import NMF

from src.models.base import (
    BaseRecommender,
    _l2_normalize_rows,
    _top_k_cosine_from_normalized,
)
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


class _BaseHardBiclusteringRecommender(BaseRecommender):
    """Shared discriminative subspace-weighted recommendation logic for hard bi-clustering."""

    def __init__(self, n_row_clusters: int) -> None:
        if n_row_clusters <= 0:
            raise ValueError(f"n_row_clusters must be positive, got {n_row_clusters}")
        self._n_row_clusters = n_row_clusters
        self.X_clean_: np.ndarray | None = None
        self.row_labels_: np.ndarray | None = None
        self.column_labels_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.cluster_members_: dict[int, np.ndarray] = {}
        self.cluster_weights_: dict[int, np.ndarray] = {}
        self.cluster_sqrt_weights_: dict[int, np.ndarray] = {}
        self.cluster_weighted_norm_: dict[int, np.ndarray] = {}
        self.cluster_mean_profiles_norm_: dict[int, np.ndarray] = {}
        self.non_empty_clusters_: list[int] = []

    def _build_subspace_cache(
        self,
        X_clean: np.ndarray,
        row_labels: np.ndarray,
        column_labels: np.ndarray,
        matched_col_boost: float = 1.0,
    ) -> None:
        """Precompute discriminative feature weights, weighted normalized rows, and cluster profiles."""
        self.X_clean_ = X_clean
        self.row_labels_ = np.asarray(row_labels, dtype=np.int32)
        self.column_labels_ = np.asarray(column_labels, dtype=np.int32)
        self.labels_ = self.row_labels_

        global_mean = X_clean.mean(axis=0, dtype=np.float64).astype(np.float32)
        n_features = X_clean.shape[1]

        self.cluster_members_ = {}
        self.cluster_weights_ = {}
        self.cluster_sqrt_weights_ = {}
        self.cluster_weighted_norm_ = {}
        self.cluster_mean_profiles_norm_ = {}
        self.non_empty_clusters_ = []

        for r in range(self._n_row_clusters):
            members = np.flatnonzero(self.row_labels_ == r).astype(np.int64)
            self.cluster_members_[r] = members
            if members.size == 0:
                self.cluster_weights_[r] = np.full(n_features, 1e-3, dtype=np.float32)
                self.cluster_sqrt_weights_[r] = np.sqrt(self.cluster_weights_[r])
                continue

            self.non_empty_clusters_.append(r)
            mu_r = X_clean[members].mean(axis=0, dtype=np.float64).astype(np.float32)
            w_r = np.maximum(np.float32(0.0), mu_r - global_mean) + np.float32(1e-3)
            if matched_col_boost != 1.0:
                col_mask = self.column_labels_ == r
                if np.any(col_mask):
                    w_r = np.where(col_mask, w_r * np.float32(matched_col_boost), w_r)

            sqrt_w_r = np.sqrt(w_r).astype(np.float32)
            self.cluster_weights_[r] = w_r
            self.cluster_sqrt_weights_[r] = sqrt_w_r
            self.cluster_weighted_norm_[r] = _l2_normalize_rows(
                X_clean[members] * sqrt_w_r
            ).astype(np.float32, copy=False)

            profile_norm = float(np.linalg.norm(mu_r))
            self.cluster_mean_profiles_norm_[r] = (
                (mu_r / np.float32(profile_norm)) if profile_norm > 0.0 else mu_r
            )

    def get_labels(self) -> np.ndarray | None:
        if self.labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.labels_

    def _recommend_single_query_fallback(
        self,
        q: int,
        q_cluster: int,
        k: int,
        artist_ids: np.ndarray | None,
        exclude_same_artist: bool,
    ) -> list[int]:
        """Expand from q_cluster to nearest non-empty row-clusters by profile cosine similarity."""
        assert self.X_clean_ is not None
        q_artist = artist_ids[q] if (exclude_same_artist and artist_ids is not None) else None

        sqrt_w = self.cluster_sqrt_weights_[q_cluster]
        q_weighted = self.X_clean_[q] * sqrt_w
        q_norm_val = float(np.linalg.norm(q_weighted))
        q_vec = (q_weighted / np.float32(q_norm_val)) if q_norm_val > 0.0 else q_weighted

        if q_cluster in self.cluster_mean_profiles_norm_:
            q_profile = self.cluster_mean_profiles_norm_[q_cluster]
            other_non_empty = [c for c in self.non_empty_clusters_ if c != q_cluster]
            if other_non_empty:
                other_profiles = np.vstack(
                    [self.cluster_mean_profiles_norm_[c] for c in other_non_empty]
                )
                prof_sims = other_profiles @ q_profile
                ordered_others = [
                    other_non_empty[int(i)]
                    for i in np.lexsort((other_non_empty, -prof_sims))
                ]
            else:
                ordered_others = []
            cluster_order = [q_cluster] + ordered_others
        else:
            cluster_order = list(self.non_empty_clusters_)

        selected: list[int] = []
        for cid in cluster_order:
            members = self.cluster_members_.get(cid)
            if members is None or members.size == 0:
                continue

            mask = members != q
            if q_artist is not None and artist_ids is not None:
                mask &= artist_ids[members] != q_artist

            eligible = members[mask]
            if eligible.size == 0:
                continue

            cand_weighted_norm = _l2_normalize_rows(
                self.X_clean_[eligible] * sqrt_w
            ).astype(np.float32, copy=False)
            sims = cand_weighted_norm @ q_vec
            order = np.lexsort((eligible, -sims))
            needed = k - len(selected)
            selected.extend(int(eligible[i]) for i in order[:needed])
            if len(selected) >= k:
                break

        if len(selected) < k:
            raise ValueError(
                f"Fewer than k={k} eligible candidates remain for query {q} "
                f"(found {len(selected)})."
            )
        return selected[:k]

    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        if self.X_clean_ is None or self.row_labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if exclude_same_artist and artist_ids is None:
            raise ValueError("artist_ids must be provided when exclude_same_artist=True")

        q_arr = np.asarray(query_indices, dtype=np.int64)
        if q_arr.size == 0:
            return {}

        q_clusters = self.row_labels_[q_arr]
        recommendations: dict[int, list[int]] = {}

        for cid in np.unique(q_clusters):
            cid_int = int(cid)
            q_in_cid = q_arr[q_clusters == cid_int]
            members = self.cluster_members_.get(cid_int, np.empty(0, dtype=np.int64))

            if members.size >= k + 1 and cid_int in self.cluster_weighted_norm_:
                # Map global query indices to positions inside members for O(1) lookup.
                member_pos = np.searchsorted(members, q_in_cid)
                C_norm = self.cluster_weighted_norm_[cid_int]
                Q_norm = C_norm[member_pos]
                try:
                    batch_recs = _top_k_cosine_from_normalized(
                        Q_norm=Q_norm,
                        C_norm=C_norm,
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
                recommendations[q] = self._recommend_single_query_fallback(
                    q=q,
                    q_cluster=cid_int,
                    k=k,
                    artist_ids=artist_ids,
                    exclude_same_artist=exclude_same_artist,
                )

        return {int(q): recommendations[int(q)] for q in q_arr}

    def get_bicluster_profile(
        self,
        b_idx: int,
        feature_names: list[str],
        top_features: int = 8,
    ) -> dict[str, Any]:
        if self.X_clean_ is None or self.row_labels_ is None or self.column_labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if b_idx < 0 or b_idx >= self._n_row_clusters:
            raise ValueError(f"b_idx must be in [0, {self._n_row_clusters}), got {b_idx}")
        if len(feature_names) != self.X_clean_.shape[1]:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) must match X columns ({self.X_clean_.shape[1]})."
            )
        if top_features <= 0:
            raise ValueError(f"top_features must be positive, got {top_features}")

        weights = self.cluster_weights_[b_idx]
        top_idx = np.argsort(-weights)[: min(top_features, len(feature_names))]
        top_feat_list = [
            {"feature": str(feature_names[int(i)]), "weight": float(weights[int(i)])}
            for i in top_idx
        ]
        members = self.cluster_members_[b_idx]
        matched_cols = np.flatnonzero(self.column_labels_ == b_idx)
        return {
            "bicluster_idx": int(b_idx),
            "n_tracks": int(members.size),
            "member_indices": members.tolist(),
            "top_features": top_feat_list,
            "matched_col_indices": matched_cols.tolist(),
        }


class SpectralBiclusteringRecommender(_BaseHardBiclusteringRecommender):
    """Checkerboard Spectral Bi-clustering recommender (method='scale')."""

    def __init__(
        self,
        n_row_clusters: int = 16,
        n_col_clusters: int = 6,
        method: str = "scale",
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        if n_col_clusters <= 0:
            raise ValueError(f"n_col_clusters must be positive, got {n_col_clusters}")
        if method == "log":
            raise ValueError("SpectralBiclusteringRecommender forbids method='log'; use method='scale'.")
        super().__init__(n_row_clusters=n_row_clusters)
        self.n_row_clusters = n_row_clusters
        self.n_col_clusters = n_col_clusters
        self.method = method
        self.n_init = n_init
        self.random_state = random_state
        self.model_: SpectralBiclustering | None = None

    def fit(self, X: np.ndarray) -> "SpectralBiclusteringRecommender":
        X_clean = _validate_non_negative_matrix(X)
        min_dim = min(X_clean.shape)
        if min_dim < 2:
            raise ValueError(f"SpectralBiclustering requires at least 2 rows and 2 columns, got {X_clean.shape}.")

        n_components = max(
            1,
            min(max(self.n_row_clusters, self.n_col_clusters), min_dim - 1),
        )
        n_best = min(n_components, max(3, min(n_components // 2, 12)))

        self.model_ = SpectralBiclustering(
            n_clusters=(self.n_row_clusters, self.n_col_clusters),
            method=self.method,
            n_components=n_components,
            n_best=n_best,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.model_.fit(X_clean)
        self._build_subspace_cache(
            X_clean=X_clean,
            row_labels=self.model_.row_labels_,
            column_labels=self.model_.column_labels_,
            matched_col_boost=1.0,
        )
        return self


class SpectralCoclusteringRecommender(_BaseHardBiclusteringRecommender):
    """Block-diagonal Spectral Co-clustering recommender with matched column-cluster weighting."""

    def __init__(
        self,
        n_clusters: int = 12,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        super().__init__(n_row_clusters=n_clusters)
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state
        self.model_: SpectralCoclustering | None = None

    def fit(self, X: np.ndarray) -> "SpectralCoclusteringRecommender":
        X_clean = _validate_non_negative_matrix(X)
        self.model_ = SpectralCoclustering(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.model_.fit(X_clean)
        self._build_subspace_cache(
            X_clean=X_clean,
            row_labels=self.model_.row_labels_,
            column_labels=self.model_.column_labels_,
            matched_col_boost=1.0,
        )
        return self
