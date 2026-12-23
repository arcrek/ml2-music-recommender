"""Shared recommender interfaces and utilities."""

from src.models.base import (
    BaseRecommender,
    top_k_cosine_neighbors,
    verify_data_manifest,
)

__all__ = [
    "BaseRecommender",
    "top_k_cosine_neighbors",
    "verify_data_manifest",
]
