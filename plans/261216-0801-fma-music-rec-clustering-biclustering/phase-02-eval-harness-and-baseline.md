---
phase: 2
title: "Phase 2: 3-Layer Evaluation Harness & Cosine KNN Baseline"
status: todo
priority: P1
effort: 3d
dependencies: []
owner: "Member 2"
deadline: "2026-12-18"
---

# Phase 2: 3-Layer Evaluation Harness & Cosine KNN Baseline

*(Runs in parallel with Phase 1 on **16/12 – 18/12** using synthetic numpy fixtures until Phase 1 artifacts freeze on 18/12.)*

## Goal

Deliver the shared `BaseRecommender` contract, the 3-layer evaluation harness (`src/evaluate.py`) with a single shared `X_eval` reference space, labeled-candidate `genre_precision@10`, artist-shortcut diagnostics, and the matched-space `CosineKNNBaseline` by **18/12 (Test Pass 1)**.

## Files to Create / Modify

- Create: `src/models/__init__.py`
- Create: `src/models/base.py` (`BaseRecommender`, batch-safe `top_k_cosine_neighbors(X_query, X_cand, cand_indices, query_indices, k=10, artist_ids=None, exclude_same_artist=False)`, and `verify_data_manifest`)
- Create: `src/evaluate.py` (`evaluate_predictions`, `evaluate_model`, locked lowercase CSV schema, and `save_best_config` / `load_best_config`)
- Create: `src/models/baseline.py` (`CosineKNNBaseline` — brute-force exact cosine similarity, evaluated on all 3 spaces: `X_std_full`, `X_pca`, and `X_bi_minmax`)
- Create: `tests/test_evaluate.py` (verifies exact math for Purity, Rand/ARI, Jaccard, Quantization Error, Davies-Bouldin, Silhouette, labeled-candidate Genre Precision@10 with `n_labeled == 0` guard, `same_artist_rate@10`, self-exclusion guard, and `best_*.json` schema)
- Create: `tests/test_baseline.py` (verifies `CosineKNNBaseline` returns `get_labels() is None`, exactly $k=10$ unique neighbors, never returns self, and supports `exclude_same_artist=True`)

## Requirements

- [ ] <!-- Red-Team Fix #6 --> **Model interface:** Every model implements `fit(X: np.ndarray) -> self`, `get_labels() -> np.ndarray | None`, and `recommend(query_indices: np.ndarray, k: int = 10, artist_ids: np.ndarray | None = None, exclude_same_artist: bool = False) -> dict[int, list[int]]`.
- [ ] **Self-exclusion guard:** `evaluate_predictions()` raises `ValueError` if any query track `q` appears in its own Top-$k$ recommendations or if duplicates exist.
- [ ] <!-- Red-Team Fix #5 --> **Locked Shared Evaluation Reference Spaces (`evaluate_model` signature):**
  `evaluate_model(model, X_fit, X_eval_internal, X_eval_cosine, tracks_meta, query_indices, model_name, family, feature_set, n_clusters=None, n_col_clusters=None, k=10)`
  - All cross-model **Internal metrics** (`davies_bouldin`, `quantization_error`, `silhouette`) are computed on ONE shared reference space **`X_eval_internal = X_pca.npy`** (explicitly caveating in the report that Internal metrics measure global compactness rather than bicluster subspace coherence).
  - `mean_cosine_sim@10` is computed on ONE shared space **`X_eval_cosine = X_std_full.npy`**.
- [ ] **3-Layer Metrics:**
  1. **Internal Validation (*DM3 tr. 44–45*, skipped with `NaN` when `labels is None`):**
     - `davies_bouldin` (lower better), `quantization_error` ($\frac{1}{N}\sum_k\sum_{x\in C_k}\|x - w_k\|_2$, lower better), `silhouette` (cosine, `sample_size=3000, random_state=42`, higher better).
  2. **External Validation (*DM3 tr. 47–53*, on the 9,355 labeled tracks ONLY; `NaN` when `labels is None`):**
     - `purity` ($\frac{1}{N_{\text{lbl}}}\sum_k \max_l n_{lk}$), `rand_index`, `ari`, and contingency-matrix `jaccard` ($O(N + KL)$).
  3. **RecSys Top-10 Metrics (computed on `query_indices`):**
     - <!-- Red-Team Fix #3 --> `genre_precision@10`: computed with fixed denominator `k=10` over **labeled candidates** (filtering Top-10 to `is_labeled == True` for genre precision, while separately computing `unlabeled_rate@10` on the full 13,129-track Top-10 — eliminating `0/0 = NaN` and unlabeled-gaming!).
     - <!-- Red-Team Fix #3 --> `macro_genre_precision@10`: averaged equally across the **11 genres with $n \ge 50$** (explicitly reporting `Experimental` $n=17$ separately in `test_metrics_by_genre.csv` so 1–2 tracks cannot swing Macro P@10 by ±8%).
     - <!-- Red-Team Fix #2 --> `same_artist_rate@10` (fraction of Top-10 sharing `artist_id` with query) AND `artist_excl_genre_p10` (Genre Precision@10 with `exclude_same_artist=True`).
     - `mean_cosine_sim@10`, `coverage@10` (unique recommended tracks / 13,129), `fit_time_s`, `query_ms_per_track`.
- [ ] <!-- Red-Team Fix #6 --> **Locked CSV columns:** `model`, `family`, `feature_set`, `n_clusters`, `n_col_clusters`, `davies_bouldin`, `quantization_error`, `silhouette`, `purity`, `rand_index`, `ari`, `jaccard`, `genre_precision@10`, `macro_genre_precision@10`, `artist_excl_genre_p10`, `same_artist_rate@10`, `unlabeled_rate@10`, `mean_cosine_sim@10`, `coverage@10`, `fit_time_s`, `query_ms_per_track`.

## Implementation Steps

1. Write `src/models/base.py` with `BaseRecommender`, `top_k_cosine_neighbors` (supporting `exclude_same_artist`), and `verify_data_manifest`.
2. Write `src/evaluate.py` implementing `evaluate_predictions()`, `evaluate_model()`, contingency-matrix `purity`/`jaccard`, and `save_best_config` / `load_best_config`.
3. Write `src/models/baseline.py` (`CosineKNNBaseline`) and evaluate it on all 3 feature spaces (`std_full`, `pca`, `bi_minmax`) on `val_queries` saving `results/val_baseline.csv`.
4. Write `tests/test_evaluate.py` and `tests/test_baseline.py` and verify 100% pass.

## Todo

- [ ] Implement `src/models/base.py` and `src/evaluate.py`
- [ ] Implement `src/models/baseline.py` (`CosineKNNBaseline`)
- [ ] Pass `tests/test_evaluate.py` and `tests/test_baseline.py` (**Test Pass 1 — 18/12**)
- [ ] Save matched-space `results/val_baseline.csv` (`std_full`, `pca`, `bi_minmax`)

## Verification (Test Pass 1 — 18/12)

```bash
pytest -v tests/test_data_prep.py tests/test_evaluate.py tests/test_baseline.py
```

## Success Criteria

- **Test Pass 1 Gate (18/12 Evening):** All unit tests pass; `CosineKNNBaseline` establishes matched-space ceilings (`std_full`, `pca`, `bi_minmax`) on `val_queries`, unblocking Members 3 & 4 on 19/12 morning.
