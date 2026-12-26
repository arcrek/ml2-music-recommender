"""Shared recommender interface, batched cosine neighbor search, and manifest verification."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DATA_PROCESSED_DIR, SEED, compute_file_hash

EXPECTED_PROCESSED_ARTIFACTS: tuple[str, ...] = (
    "X_std_full.npy",
    "X_pca.npy",
    "X_bi_minmax.npy",
    "X_echo_std.npy",
    "X_echo_minmax.npy",
    "feature_names_bi.json",
    "tracks_meta.parquet",
    "query_indices.json",
)


class BaseRecommender(ABC):
    """Locked interface shared by all baseline, clustering, and bi-clustering models."""

    @abstractmethod
    def fit(self, X: np.ndarray) -> BaseRecommender:
        """Fit the recommender on a 2D feature matrix and return self."""

    @abstractmethod
    def get_labels(self) -> np.ndarray | None:
        """Return 1D cluster labels for all tracks, or None for non-clustering models."""

    @abstractmethod
    def recommend(
        self,
        query_indices: np.ndarray,
        k: int = 10,
        artist_ids: np.ndarray | None = None,
        exclude_same_artist: bool = False,
    ) -> dict[int, list[int]]:
        """Return Top-k recommended track indices for each query index."""


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """L2-normalize matrix rows while keeping zero-norm rows as zeros (never NaN)."""
    if not np.isfinite(X).all():
        raise ValueError("Input feature matrix must contain only finite values.")
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return X / safe_norms


def _validate_recommend_inputs(
    n_tracks: int,
    query_indices: np.ndarray,
    k: int,
    artist_ids: np.ndarray | None,
    exclude_same_artist: bool,
) -> tuple[np.ndarray, int]:
    """Validate recommend() inputs before indexing model matrices."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    k_int = int(k)

    if exclude_same_artist:
        if artist_ids is None:
            raise ValueError("artist_ids must be provided when exclude_same_artist=True")
        artist_arr = np.asarray(artist_ids)
        if artist_arr.ndim != 1 or len(artist_arr) != n_tracks:
            raise ValueError(
                f"artist_ids length ({len(artist_arr)}) must match fitted rows ({n_tracks})."
            )

    q_raw = np.asarray(query_indices)
    if q_raw.ndim != 1:
        raise ValueError("query_indices must be a 1D array.")
    if q_raw.size == 0:
        if q_raw.dtype != np.float64 and not np.issubdtype(q_raw.dtype, np.integer):
            raise ValueError(
                f"query_indices must contain integers, got dtype {q_raw.dtype}."
            )
        return np.empty(0, dtype=np.int64), k_int
    if not np.issubdtype(q_raw.dtype, np.integer):
        raise ValueError(
            f"query_indices must contain integers, got dtype {q_raw.dtype}."
        )

    q_arr = q_raw.astype(np.int64, copy=False)
    if np.any(q_arr < 0) or np.any(q_arr >= n_tracks):
        raise ValueError(f"query_indices must be in [0, {n_tracks}).")
    if len(np.unique(q_arr)) != len(q_arr):
        raise ValueError("query_indices must not contain duplicates.")

    return q_arr, k_int


def _exact_dot_shortlist(
    q_vec: np.ndarray,
    C_norm: np.ndarray,
    short_pos: np.ndarray,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute batch-invariant float64 dot products for shortlisted candidates."""
    q64 = np.ascontiguousarray(q_vec, dtype=np.float64)
    n_short = len(short_pos)
    out = np.empty(n_short, dtype=np.float64)
    for start in range(0, n_short, chunk_size):
        end = min(start + chunk_size, n_short)
        c64 = np.ascontiguousarray(C_norm[short_pos[start:end]], dtype=np.float64)
        out[start:end] = np.sum(c64 * q64, axis=1, dtype=np.float64)
    return out


def _top_k_cosine_from_normalized(
    Q_norm: np.ndarray,
    C_norm: np.ndarray,
    cand_indices: np.ndarray,
    query_indices: np.ndarray,
    k: int = 10,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = False,
    batch_size: int = 256,
) -> dict[int, list[int]]:
    """Extract deterministic, batch-invariant Top-k cosine neighbors from normalized matrices."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError(f"k must be positive, got {k}")
    k = int(k)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    batch_size = int(batch_size)

    if Q_norm.ndim != 2 or C_norm.ndim != 2:
        raise ValueError("X_query and X_cand must be 2D arrays.")
    if Q_norm.shape[1] != C_norm.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_query has {Q_norm.shape[1]}, X_cand has {C_norm.shape[1]}"
        )

    q_idx = np.asarray(query_indices, dtype=np.int64)
    c_idx = np.asarray(cand_indices, dtype=np.int64)
    if q_idx.ndim != 1 or len(q_idx) != Q_norm.shape[0]:
        raise ValueError("query_indices length must match X_query row count.")
    if c_idx.ndim != 1 or len(c_idx) != C_norm.shape[0]:
        raise ValueError("cand_indices length must match X_cand row count.")
    if len(np.unique(q_idx)) != len(q_idx):
        raise ValueError("query_indices must not contain duplicates.")
    if len(np.unique(c_idx)) != len(c_idx):
        raise ValueError("cand_indices must not contain duplicates.")

    if exclude_same_artist:
        if artist_ids is None:
            raise ValueError("artist_ids is required when exclude_same_artist=True.")
        artist_arr = np.asarray(artist_ids)
        cand_artists = artist_arr[c_idx]
        query_artists = artist_arr[q_idx]
    else:
        cand_artists = None
        query_artists = None

    n_queries = len(q_idx)
    n_cands = len(c_idx)
    if n_queries == 0:
        return {}
    if n_cands < k:
        raise ValueError(f"Requested k={k}, but only {n_cands} candidates exist.")

    sim_dtype = np.result_type(Q_norm.dtype, C_norm.dtype)
    eps = float(np.finfo(sim_dtype).eps) if np.issubdtype(sim_dtype, np.floating) else 1e-7
    base_tol = 1e-4 if sim_dtype == np.float32 else 1e-11
    tol = max(base_tol, 16.0 * eps * math.sqrt(max(1, Q_norm.shape[1])))

    results: dict[int, list[int]] = {}
    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        q_batch = q_idx[start:end]
        sims = Q_norm[start:end] @ C_norm.T

        mask = c_idx[None, :] == q_batch[:, None]
        if exclude_same_artist and cand_artists is not None and query_artists is not None:
            mask = mask | (cand_artists[None, :] == query_artists[start:end, None])

        sims[mask] = -np.inf

        eligible_counts = np.sum(~mask, axis=1)
        if np.any(eligible_counts < k):
            bad_pos = int(np.flatnonzero(eligible_counts < k)[0])
            raise ValueError(
                f"Fewer than k={k} eligible candidates remain for query {int(q_batch[bad_pos])} "
                f"(found {int(eligible_counts[bad_pos])})."
            )

        # Stage 1: fast O(M) partition gives k-th GEMM similarity threshold.
        # Stage 2: re-score shortlist (>= thresh - tol) with batch-invariant float64 dot products
        # so BLAS GEMM/GEMV blocking differences never perturb Top-k ordering or near-ties.
        thresholds = np.partition(sims, n_cands - k, axis=1)[:, n_cands - k]
        for row_i, query_id in enumerate(q_batch):
            q_vec = Q_norm[start + row_i]
            if not np.any(q_vec):
                eligible_pos = np.flatnonzero(~mask[row_i])
                eligible_cands = c_idx[eligible_pos]
                if len(eligible_pos) > k:
                    pick = np.argpartition(eligible_cands, k - 1)[:k]
                    eligible_pos = eligible_pos[pick]
                    eligible_cands = c_idx[eligible_pos]
                chosen = eligible_pos[np.argsort(eligible_cands, kind="mergesort")]
                results[int(query_id)] = [int(c_idx[pos]) for pos in chosen]
                continue

            row_sims = sims[row_i]
            thresh = float(thresholds[row_i])
            short_pos = np.flatnonzero(row_sims >= thresh - tol)
            exact_sims = _exact_dot_shortlist(q_vec, C_norm, short_pos)

            order = np.lexsort((c_idx[short_pos], -exact_sims))[:k]
            chosen = short_pos[order]
            results[int(query_id)] = [int(c_idx[pos]) for pos in chosen]

    return results


def top_k_cosine_neighbors(
    X_query: np.ndarray,
    X_cand: np.ndarray,
    cand_indices: np.ndarray,
    query_indices: np.ndarray,
    k: int = 10,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = False,
    batch_size: int = 256,
) -> dict[int, list[int]]:
    """Compute exact batched Top-k cosine neighbors with self and optional artist exclusion."""
    X_q_raw = np.asarray(X_query)
    X_c_raw = np.asarray(X_cand)
    dtype = (
        np.float64
        if (X_q_raw.dtype == np.float64 or X_c_raw.dtype == np.float64)
        else np.float32
    )
    Q_norm = _l2_normalize_rows(X_q_raw.astype(dtype, copy=False))
    C_norm = _l2_normalize_rows(X_c_raw.astype(dtype, copy=False))

    return _top_k_cosine_from_normalized(
        Q_norm=Q_norm,
        C_norm=C_norm,
        cand_indices=cand_indices,
        query_indices=query_indices,
        k=k,
        artist_ids=artist_ids,
        exclude_same_artist=exclude_same_artist,
        batch_size=batch_size,
    )


def verify_data_manifest(
    processed_dir: Path = DATA_PROCESSED_DIR,
    expected_seed: int = SEED,
) -> dict[str, Any]:
    """Verify data_manifest.json seed and SHA-256 checksums for all 8 processed artifacts."""
    base_dir = Path(processed_dir)
    manifest_path = base_dir / "data_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing data manifest: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in {manifest_path}.")

    actual_seed = manifest.get("seed")
    if actual_seed != expected_seed:
        raise ValueError(
            f"Manifest seed mismatch: expected {expected_seed}, got {actual_seed}"
        )

    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("Manifest missing 'artifacts_sha256' mapping.")

    missing_keys = [name for name in EXPECTED_PROCESSED_ARTIFACTS if name not in artifacts]
    if missing_keys:
        raise ValueError(f"Manifest missing expected artifact hashes: {missing_keys}")

    for name in EXPECTED_PROCESSED_ARTIFACTS:
        artifact_path = base_dir / name
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing processed artifact: {artifact_path}")
        actual_hash = compute_file_hash(artifact_path, algorithm="sha256")
        expected_hash = str(artifacts[name]).lower()
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected_hash}, got {actual_hash}"
            )

    return manifest
