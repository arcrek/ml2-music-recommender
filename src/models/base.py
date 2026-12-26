"""Shared recommender interface, exact float64 Cosine Top-k search, and cluster routing."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseRecommender(ABC):
    """Unified interface for baseline, 1-way clustering, and 2-way co-clustering models."""

    @abstractmethod
    def fit(self, X: np.ndarray) -> BaseRecommender:
        """Fit the model on a 2D feature matrix and return self."""

    @abstractmethod
    def get_labels(self) -> np.ndarray | None:
        """Return 1D cluster assignments for all tracks, or None for non-clustering models."""

    @abstractmethod
    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        """Return Top-k recommended track indices for each query index."""


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization in float64 (DM2 Cosine similarity), zero-norm safe."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D feature matrix, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Input feature matrix must contain only finite values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms > 0.0, norms, 1.0)


def validate_recommend_inputs(
    n_tracks: int,
    query_indices: np.ndarray,
    k: int,
    artist_ids: np.ndarray | None,
    exclude_same_artist: bool,
) -> tuple[np.ndarray, int]:
    """Validate query indices, Top-k count, and optional artist exclusion array."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    k_int = int(k)

    if exclude_same_artist:
        if artist_ids is None:
            raise ValueError("artist_ids is required when exclude_same_artist=True.")
        artist_arr = np.asarray(artist_ids)
        if artist_arr.ndim != 1 or len(artist_arr) != n_tracks:
            raise ValueError(f"artist_ids length must match catalog size ({n_tracks}).")

    q_raw = np.asarray(query_indices)
    if q_raw.ndim != 1:
        raise ValueError("query_indices must be a 1D array.")
    if q_raw.size == 0:
        return np.empty(0, dtype=np.int64), k_int
    if not np.issubdtype(q_raw.dtype, np.integer):
        raise ValueError(f"query_indices must contain integers, got {q_raw.dtype}.")

    q_arr = q_raw.astype(np.int64, copy=False)
    if np.any(q_arr < 0) or np.any(q_arr >= n_tracks):
        raise ValueError(f"query_indices out of bounds [0, {n_tracks}).")
    if len(np.unique(q_arr)) != len(q_arr):
        raise ValueError("query_indices must not contain duplicates.")
    return q_arr, k_int


def top_k_cosine_from_normalized(
    Q_norm: np.ndarray,
    C_norm: np.ndarray,
    cand_indices: np.ndarray,
    query_indices: np.ndarray,
    k: int = 10,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = False,
    batch_size: int = 512,
) -> dict[int, list[int]]:
    """Compute exact Top-k Cosine neighbors in float64 with deterministic ID tie-breaking."""
    q_idx = np.asarray(query_indices, dtype=np.int64)
    c_idx = np.asarray(cand_indices, dtype=np.int64)
    if q_idx.size == 0:
        return {}
    if len(c_idx) < k:
        raise ValueError(f"Requested k={k}, but only {len(c_idx)} candidates exist.")

    artist_arr = np.asarray(artist_ids) if (exclude_same_artist and artist_ids is not None) else None
    cand_artists = artist_arr[c_idx] if artist_arr is not None else None
    n_cands = len(c_idx)

    results: dict[int, list[int]] = {}
    for start in range(0, len(q_idx), batch_size):
        end = min(start + batch_size, len(q_idx))
        q_batch = q_idx[start:end]
        sims = Q_norm[start:end] @ C_norm.T

        mask = c_idx[None, :] == q_batch[:, None]
        if cand_artists is not None and artist_arr is not None:
            mask |= cand_artists[None, :] == artist_arr[q_batch][:, None]
        sims[mask] = -np.inf

        eligible_counts = np.sum(~mask, axis=1)
        if np.any(eligible_counts < k):
            bad = int(q_batch[int(np.flatnonzero(eligible_counts < k)[0])])
            raise ValueError(f"Fewer than k={k} eligible candidates for query {bad}.")

        thresholds = np.partition(sims, n_cands - k, axis=1)[:, n_cands - k]
        for row_i, q_id in enumerate(q_batch):
            row_sims = sims[row_i]
            short = np.flatnonzero(row_sims >= thresholds[row_i] - 1e-12)
            order = np.lexsort((c_idx[short], -row_sims[short]))[:k]
            results[int(q_id)] = [int(c_idx[pos]) for pos in short[order]]

    return results


def recommend_within_clusters(
    X_norm: np.ndarray,
    labels: np.ndarray,
    query_indices: np.ndarray,
    k: int = 10,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = False,
) -> dict[int, list[int]]:
    """Recommend Top-k neighbors inside each query's cluster, expanding to nearest centroids if needed."""
    q_arr, k_int = validate_recommend_inputs(
        n_tracks=X_norm.shape[0],
        query_indices=query_indices,
        k=k,
        artist_ids=artist_ids,
        exclude_same_artist=exclude_same_artist,
    )
    if q_arr.size == 0:
        return {}

    artist_arr = np.asarray(artist_ids) if (exclude_same_artist and artist_ids is not None) else None
    non_empty = [int(c) for c in np.unique(labels)]
    members_by_cluster = {c: np.flatnonzero(labels == c).astype(np.int64) for c in non_empty}
    centroids: dict[int, np.ndarray] | None = None

    recommendations: dict[int, list[int]] = {}
    q_clusters = labels[q_arr]
    for cid in np.unique(q_clusters):
        cid_int = int(cid)
        q_in_cid = q_arr[q_clusters == cid_int]
        members = members_by_cluster.get(cid_int, np.empty(0, dtype=np.int64))

        if members.size == 0:
            fast_q, fallback_q = np.empty(0, dtype=np.int64), q_in_cid
        elif artist_arr is not None:
            uniq_a, counts_a = np.unique(artist_arr[members], return_counts=True)
            artist_counts = dict(zip(uniq_a.tolist(), counts_a.tolist()))
            eligible = np.array(
                [members.size - artist_counts.get(artist_arr[int(q)], 0) for q in q_in_cid]
            )
            fast_q, fallback_q = q_in_cid[eligible >= k_int], q_in_cid[eligible < k_int]
        else:
            eligible = members.size - np.isin(q_in_cid, members).astype(np.int64)
            fast_q, fallback_q = q_in_cid[eligible >= k_int], q_in_cid[eligible < k_int]

        if fast_q.size > 0:
            recommendations.update(
                top_k_cosine_from_normalized(
                    Q_norm=X_norm[fast_q],
                    C_norm=X_norm[members],
                    cand_indices=members,
                    query_indices=fast_q,
                    k=k_int,
                    artist_ids=artist_arr,
                    exclude_same_artist=exclude_same_artist,
                )
            )

        if fallback_q.size > 0 and centroids is None:
            centroids = {
                c: l2_normalize_rows(X_norm[members_by_cluster[c]].mean(axis=0, keepdims=True))[0]
                for c in non_empty
            }

        for q in fallback_q.tolist():
            assert centroids is not None
            q_vec = X_norm[q]
            others = [c for c in non_empty if c != cid_int]
            if others:
                other_mat = np.vstack([centroids[c] for c in others])
                sims = other_mat @ q_vec
                ordered_others = [others[int(i)] for i in np.lexsort((others, -sims))]
            else:
                ordered_others = []
            cluster_order = ([cid_int] if cid_int in members_by_cluster else []) + ordered_others

            selected: list[int] = []
            for next_cid in cluster_order:
                c_mems = members_by_cluster[next_cid]
                mask = c_mems != q
                if artist_arr is not None:
                    mask &= artist_arr[c_mems] != artist_arr[q]
                cand = c_mems[mask]
                if cand.size == 0:
                    continue
                c_sims = X_norm[cand] @ q_vec
                order = np.lexsort((cand, -c_sims))
                selected.extend(int(cand[i]) for i in order[: k_int - len(selected)])
                if len(selected) >= k_int:
                    break
            if len(selected) < k_int:
                raise ValueError(f"Fewer than k={k_int} eligible candidates for query {q}.")
            recommendations[int(q)] = selected[:k_int]

    return {int(q): recommendations[int(q)] for q in q_arr}
