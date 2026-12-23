"""Shared recommender interface, batched cosine neighbor search, and manifest verification."""

from __future__ import annotations

import json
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
    """Extract deterministic Top-k cosine neighbors from pre-normalized matrices."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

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

        # Partition finds exact k-th largest similarity per row in O(M); break ties by smaller cand_idx.
        thresholds = np.partition(sims, n_cands - k, axis=1)[:, n_cands - k]
        for row_i, query_id in enumerate(q_batch):
            row_sims = sims[row_i]
            thresh = thresholds[row_i]

            strict_pos = np.flatnonzero(row_sims > thresh)
            if len(strict_pos) > 1:
                order = np.lexsort((c_idx[strict_pos], -row_sims[strict_pos]))
                strict_pos = strict_pos[order]

            rem = k - len(strict_pos)
            tie_pos = np.flatnonzero(row_sims == thresh)
            tie_cands = c_idx[tie_pos]
            if len(tie_pos) > rem:
                pick = np.argpartition(tie_cands, rem - 1)[:rem]
                tie_pos = tie_pos[pick]
                tie_cands = c_idx[tie_pos]
            tie_pos = tie_pos[np.argsort(tie_cands, kind="mergesort")]

            chosen = np.concatenate((strict_pos, tie_pos))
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
