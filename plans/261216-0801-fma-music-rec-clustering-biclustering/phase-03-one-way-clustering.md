---
phase: 3
title: "Phase 3: 1-Way Clustering Recommenders"
status: todo
priority: P1
effort: 4d
dependencies: [1, 2]
owner: "Member 3"
deadline: "2026-12-22"
---

# Phase 3: 1-Way Clustering Recommenders

## Goal

Implement and tune 1-Way Clustering recommenders (`KMeansRecommender`, `MiniBatchKMeansRecommender`, `AgglomerativeRecommender`) aligned with *DM3 - Clustering*, evaluate $k$-sensitivity and PCA vs. full-feature trade-offs on `val_queries` with Pareto latency constraints, and pass **Test Pass 2 on 22/12**.

## Key Technical Guardrails

- **Explicit `n_init=10` & `random_state=42`:** `sklearn >= 1.4` defaults `KMeans(n_init="auto")` to `1`; always pass `n_init=10, random_state=42`.
- **AHC memory/runtime guard ($N = 13,129$):**
  - Use `AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward", connectivity=kneighbors_graph(X_pca, n_neighbors=20, include_self=False))` on `X_pca` (< 5s), and compare against `linkage="average", metric="cosine"` with cosine k-NN connectivity.
- **Small-cluster & artist-exclusion fallback:** If a query track's assigned cluster $C_{c(q)}$ contains fewer than $k + 1$ eligible tracks (after masking self and optionally same-artist), expand to nearest cluster centroids until $\ge k$ eligible candidates exist.
- <!-- Red-Team Fix #9 --> **Pareto $k$-selection rule:** Choose best validation config per model maximizing `artist_excl_genre_p10` (or `genre_precision@10`) subject to `query_ms_per_track <= 0.25 * baseline_ms` and `coverage@10 >= 0.30` so $k$-selection never degenerates into a giant $k=8$ cluster or tiny same-artist micro-clusters.

## Files to Create / Modify

- Create: `src/models/clustering.py` (`KMeansRecommender`, `MiniBatchKMeansRecommender`, `AgglomerativeRecommender`)
- Create: `tests/test_clustering.py` (unit tests including tiny-cluster fallback, `exclude_same_artist=True`, self-exclusion, and exact `k=10` output)
- Create: `notebooks/02_one_way_clustering.ipynb` (Colab-ready: sweeps `n_clusters` $\in \{8, 12, 16, 24, 36, 48\}$ on `X_pca` and `X_std_full`, plots Davies-Bouldin / Silhouette vs. `genre_precision@10`, saves `results/val_clustering.csv` and `results/best_clustering.json`)

## Requirements

- [ ] All 3 classes inherit `BaseRecommender`, return `labels_` of length `N`, support `exclude_same_artist`, and pass `evaluate.py` checks.
- [ ] Locked `__init__` signatures:
  - `KMeansRecommender(n_clusters=16, n_init=10, normalize_l2=True, random_state=42)`
  - `MiniBatchKMeansRecommender(n_clusters=16, batch_size=1024, n_init=10, normalize_l2=True, random_state=42)`
  - `AgglomerativeRecommender(n_clusters=16, linkage="ward", metric="euclidean", n_neighbors_conn=20)`
- [ ] Sweep `n_clusters` $\in \{8, 12, 16, 24, 36, 48\}$ on `val_queries` using shared `X_eval_internal = X_pca.npy` and `X_eval_cosine = X_std_full.npy`.
- [ ] Save best Pareto-valid validation configs via `save_best_config('results/best_clustering.json', ...)`.

## Implementation Steps

1. Implement shared `_recommend_within_cluster(X_norm, labels, centroids, query_indices, k, artist_ids, exclude_same_artist)` with nearest-centroid fallback.
2. Implement `KMeansRecommender`, `MiniBatchKMeansRecommender`, and `AgglomerativeRecommender` in `src/models/clustering.py`.
3. Write `tests/test_clustering.py` and verify `pytest`.
4. Run `notebooks/02_one_way_clustering.ipynb` on `val_queries` saving `results/val_clustering.csv` and `results/best_clustering.json`.

## Todo

- [ ] Implement 3 1-way clustering models in `src/models/clustering.py`
- [ ] Pass `tests/test_clustering.py`
- [ ] Run $k$-sweep & PCA vs. full-feature validation in `notebooks/02_one_way_clustering.ipynb`
- [ ] Save `results/val_clustering.csv` and `results/best_clustering.json` (**Test Pass 2 — 22/12**)

## Verification (Test Pass 2 — 22/12)

```bash
pytest -v tests/test_clustering.py
python -c "
from src.evaluate import load_best_config
d = load_best_config('results/best_clustering.json')
assert set(d.keys()) >= {'kmeans', 'minibatch_kmeans', 'agglomerative'}
print('1-WAY CLUSTERING OK:', list(d.keys()))
"
```

## Success Criteria

- All 3 clustering models pass unit tests, achieve $\ge 4\times$ faster `query_ms_per_track` than matched-space `CosineKNNBaseline`, and record finite Internal, External, and RecSys metrics.
