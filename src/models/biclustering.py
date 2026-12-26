"""2-Way Spectral Co-clustering music recommender (SVD + K-Means + DM3 centered subspace)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import SpectralCoclustering

from src.models.base import (
    BaseRecommender,
    _l2_normalize_rows,
    _top_k_cosine_from_normalized,
    _validate_recommend_inputs,
)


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


class SpectralCoclusteringRecommender(BaseRecommender):
    """Block-diagonal Spectral Co-clustering recommender with DM3 centered subspace contrast."""

    def __init__(
        self,
        n_clusters: int = 12,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        if n_clusters <= 0:
            raise ValueError(f"n_clusters must be positive, got {n_clusters}")
        self.n_clusters = n_clusters
        self._n_row_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state
        self.model_: SpectralCoclustering | None = None
        self.X_clean_: np.ndarray | None = None
        self.X_centered_: np.ndarray | None = None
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
    ) -> None:
        """Precompute DM3 mean-centered Z-score subspace weights and normalized co-cluster rows."""
        self.X_clean_ = X_clean
        self._n_row_clusters = self.n_clusters
        self.row_labels_ = np.asarray(row_labels, dtype=np.int32)
        self.column_labels_ = np.asarray(column_labels, dtype=np.int32)
        self.labels_ = self.row_labels_

        col_mean = X_clean.mean(axis=0, dtype=np.float64).astype(np.float32)
        col_std = np.maximum(
            X_clean.std(axis=0, dtype=np.float64).astype(np.float32),
            np.float32(1e-6),
        )
        self.X_centered_ = ((X_clean - col_mean) / col_std).astype(
            np.float32, copy=False
        )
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
                self.cluster_weights_[r] = np.full(n_features, 0.1, dtype=np.float32)
                self.cluster_sqrt_weights_[r] = np.sqrt(self.cluster_weights_[r])
                continue

            self.non_empty_clusters_.append(r)
            mu_r = (
                self.X_centered_[members]
                .mean(axis=0, dtype=np.float64)
                .astype(np.float32)
            )
            std_r = (
                self.X_centered_[members]
                .std(axis=0, dtype=np.float64)
                .astype(np.float32)
                + np.float32(0.25)
            )
            # Two-sided statistical contrast: rewards both elevated and suppressed signature features.
            w_r = (np.abs(mu_r) / std_r) + np.float32(0.1)
            sqrt_w_r = np.sqrt(w_r).astype(np.float32)

            self.cluster_weights_[r] = w_r
            self.cluster_sqrt_weights_[r] = sqrt_w_r
            self.cluster_weighted_norm_[r] = _l2_normalize_rows(
                self.X_centered_[members] * sqrt_w_r
            ).astype(np.float32, copy=False)

            profile_norm = float(np.linalg.norm(mu_r))
            self.cluster_mean_profiles_norm_[r] = (
                (mu_r / np.float32(profile_norm)) if profile_norm > 0.0 else mu_r
            )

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
        )
        return self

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
        """Expand from q_cluster to nearest non-empty co-clusters by centered profile cosine."""
        assert self.X_centered_ is not None
        q_artist = artist_ids[q] if (exclude_same_artist and artist_ids is not None) else None

        sqrt_w = self.cluster_sqrt_weights_[q_cluster]
        q_weighted = self.X_centered_[q] * sqrt_w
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
                self.X_centered_[eligible] * sqrt_w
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
        if self.X_centered_ is None or self.row_labels_ is None:
            raise RuntimeError("Model has not been fitted yet.")

        q_arr, k_int = _validate_recommend_inputs(
            n_tracks=self.X_centered_.shape[0],
            query_indices=query_indices,
            k=k,
            artist_ids=artist_ids,
            exclude_same_artist=exclude_same_artist,
        )
        if q_arr.size == 0:
            return {}

        artist_arr = (
            np.asarray(artist_ids) if (exclude_same_artist and artist_ids is not None) else None
        )
        q_clusters = self.row_labels_[q_arr]
        recommendations: dict[int, list[int]] = {}

        for cid in np.unique(q_clusters):
            cid_int = int(cid)
            q_in_cid = q_arr[q_clusters == cid_int]
            members = self.cluster_members_.get(cid_int, np.empty(0, dtype=np.int64))

            if members.size == 0 or cid_int not in self.cluster_weighted_norm_:
                fast_q = np.empty(0, dtype=np.int64)
                fallback_q = q_in_cid
            elif exclude_same_artist and artist_arr is not None:
                member_artist_counts: dict[object, int] = {}
                for artist_val in artist_arr[members].tolist():
                    member_artist_counts[artist_val] = member_artist_counts.get(artist_val, 0) + 1
                local_eligible = np.array(
                    [
                        members.size - member_artist_counts.get(artist_arr[int(q)], 0)
                        for q in q_in_cid
                    ],
                    dtype=np.int64,
                )
                fast_q = q_in_cid[local_eligible >= k_int]
                fallback_q = q_in_cid[local_eligible < k_int]
            else:
                local_eligible = np.full(q_in_cid.size, members.size - 1, dtype=np.int64)
                fast_q = q_in_cid[local_eligible >= k_int]
                fallback_q = q_in_cid[local_eligible < k_int]

            if fast_q.size > 0:
                member_pos = np.searchsorted(members, fast_q)
                C_norm = self.cluster_weighted_norm_[cid_int]
                Q_norm = C_norm[member_pos]
                batch_recs = _top_k_cosine_from_normalized(
                    Q_norm=Q_norm,
                    C_norm=C_norm,
                    cand_indices=members,
                    query_indices=fast_q,
                    k=k_int,
                    artist_ids=artist_arr,
                    exclude_same_artist=exclude_same_artist,
                )
                recommendations.update(batch_recs)

            for q_raw in fallback_q:
                q = int(q_raw)
                recommendations[q] = self._recommend_single_query_fallback(
                    q=q,
                    q_cluster=cid_int,
                    k=k_int,
                    artist_ids=artist_arr,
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
