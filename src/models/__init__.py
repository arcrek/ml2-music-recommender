"""Shared recommender interfaces and utilities."""

from src.models.base import (
    BaseRecommender,
    l2_normalize_rows,
    recommend_within_clusters,
    top_k_cosine_from_normalized,
)

__all__ = [
    "BaseRecommender",
    "l2_normalize_rows",
    "recommend_within_clusters",
    "top_k_cosine_from_normalized",
]
