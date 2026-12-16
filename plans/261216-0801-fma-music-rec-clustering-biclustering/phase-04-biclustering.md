---
phase: 4
title: "Phase 4: Bi-clustering Recommenders"
status: todo
priority: P1
effort: 4d
dependencies: [1, 2]
owner: "Member 4"
deadline: "2026-12-22"
---

# Phase 4: Bi-clustering Recommenders

## Goal

Implement and tune Bi-clustering recommenders (`SpectralBiclusteringRecommender`, `SpectralCoclusteringRecommender`, `NMFSoftBiclusteringRecommender`) on the non-negative interpretable matrix `X_bi_minmax.npy` (`13,129 × ~154`), ranking Top-10 neighbors using **discriminative bicluster feature subspaces**, expose public export attributes for Phase 5, and pass **Test Pass 2 on 22/12**.

## Key Technical Guardrails

- <!-- Red-Team Fix #4 --> **Strict non-negativity validation:** Explicitly raise `ValueError("Bi-clustering requires non-negative X")` if `(X < 0).any()` (never silently clip negative values). Only add `+ 1e-8` to zero-sum rows/columns if any row/col sum equals `0.0`.
- **`SpectralBiclustering` (`method="scale"`):** Never use `method="log"`; set `n_components = min(max(n_row_clusters, n_col_clusters), min(X.shape) - 1)` and `n_best = max(3, min(n_components // 2, 12))` with `n_init=10, random_state=42`.
- **`NMF` (`sklearn >= 1.4`):** Use `init="nndsvda"` (falling back to `init="random"` automatically if `n_components > min(X.shape)`), `solver="cd"`, `beta_loss="frobenius"`, `alpha_W=0.01`, `alpha_H="same"`, `max_iter=300`, `random_state=42`.
- <!-- Red-Team Fix #8 --> **Discriminative Subspace-Weighted Top-10 Recommendation:**
  - **Hard Bi-clustering (`SpectralBiclustering` / `SpectralCoclustering`):** Guard against empty row-clusters (`len(C_r) == 0`). For non-empty row-cluster $r$, compute **discriminative feature weights** relative to the global mean $\mu_{\text{global}}$:
    $$w_f^{(r)} = \max\bigl(0,\; \mu_f^{(r)} - \mu_f^{\text{global}}\bigr) + 10^{-3}$$
    so features uniquely elevated in bicluster $r$ drive similarity rather than globally high-mean features. Compute weighted Cosine Similarity within $C_r$; if $|C_r|$ has fewer than $k$ eligible tracks (after masking self / same-artist), expand to nearest non-empty row-clusters ranked by Cosine distance between row-cluster mean profiles $\mu^{(r)}$.
  - **Soft/Overlapping Bi-clustering (`NMF`):** Factorize $X \approx W H$ ($W \in \mathbb{R}_{\ge 0}^{N \times K}$, $H \in \mathbb{R}_{\ge 0}^{K \times F}$). Rank candidates by Cosine Similarity in $W$-space (optionally blended with discriminative subspace-weighted `X`) and assign hard labels `argmax(W, axis=1)` for Internal/External comparison.
- <!-- Red-Team Fix #6 --> **Public Post-Fit Export Attributes & Interpretability API:**
  - `SpectralBiclusteringRecommender` and `SpectralCoclusteringRecommender` MUST expose `row_labels_` (1D int array, shape `(N,)`) and `column_labels_` (1D int array, shape `(F,)`).
  - `NMFSoftBiclusteringRecommender` MUST expose `W_` (float32 `(N, K)`) and `H_` (float32 `(K, F)`).
  - All 3 expose `get_bicluster_profile(b_idx: int, feature_names: list[str], top_features: int = 8) -> dict` returning top defining audio/BPM/instrument features and member track indices.

## Files to Create / Modify

- Create: `src/models/biclustering.py` (`SpectralBiclusteringRecommender`, `SpectralCoclusteringRecommender`, `NMFSoftBiclusteringRecommender`)
- Create: `tests/test_biclustering.py` (unit tests including negative-input `ValueError` check, zero-row & empty-cluster guards, `exclude_same_artist=True`, public export attributes `row_labels_`/`column_labels_`/`W_`/`H_`, `get_bicluster_profile()`, and exact `k=10` output)
- Create: `notebooks/03_biclustering.ipynb` (Colab-ready: sweeps `n_clusters` $\in \{8, 12, 16, 24, 36\}$ for `SpectralCoclustering` and `NMF`, and `(n_row, n_col)` $\in \{(8,4), (12,6), (16,8), (24,8)\}$ for `SpectralBiclustering` on `val_queries` using Pareto latency rule; saves `results/val_biclustering.csv` and `results/best_biclustering.json`)

## Requirements

- [ ] All 3 classes inherit `BaseRecommender`, return `labels_` of length `N`, pin `random_state=42`, expose public export attributes, and pass `evaluate.py` checks.
- [ ] Locked `__init__` signatures:
  - `SpectralBiclusteringRecommender(n_row_clusters=16, n_col_clusters=6, method="scale", n_init=10, random_state=42)`
  - `SpectralCoclusteringRecommender(n_clusters=12, n_init=10, random_state=42)`
  - `NMFSoftBiclusteringRecommender(n_components=16, alpha_W=0.01, max_iter=300, random_state=42)`
- [ ] Save best Pareto-valid validation configs via `save_best_config('results/best_biclustering.json', ...)`.

## Implementation Steps

1. Implement `SpectralBiclusteringRecommender` with `ValueError` negative guard, dynamic `n_components`/`n_best`, discriminative weights `max(0, mu_r - mu_global) + 1e-3`, nearest-profile fallback, `row_labels_`/`column_labels_`, and `get_bicluster_profile()`.
2. Implement `SpectralCoclusteringRecommender` with matched column-cluster discriminative weighting, `row_labels_`/`column_labels_`, and `get_bicluster_profile()`.
3. Implement `NMFSoftBiclusteringRecommender` (`init="nndsvda"`, `alpha_W`/`alpha_H`, `W_`/`H_`) with $W$-space Cosine ranking and `get_bicluster_profile()`.
4. Write `tests/test_biclustering.py` and verify `pytest`.
5. Run `notebooks/03_biclustering.ipynb` on `val_queries` saving `results/val_biclustering.csv` (using `n_clusters` & `n_col_clusters` columns) and `results/best_biclustering.json`.

## Todo

- [ ] Implement 3 bi-clustering models in `src/models/biclustering.py`
- [ ] Pass `tests/test_biclustering.py`
- [ ] Run validation sweeps in `notebooks/03_biclustering.ipynb`
- [ ] Save `results/val_biclustering.csv` and `results/best_biclustering.json` (**Test Pass 2 — 22/12**)

## Verification (Test Pass 2 — 22/12)

```bash
pytest -v tests/test_biclustering.py
python -c "
from src.evaluate import load_best_config
d = load_best_config('results/best_biclustering.json')
assert set(d.keys()) >= {'spectral_biclustering', 'spectral_coclustering', 'nmf_soft_biclustering'}
print('BICLUSTERING OK:', list(d.keys()))
"
```

## Success Criteria

- **Test Pass 2 Gate (22/12 Evening):** All 6 clustering/bi-clustering models pass `pytest`, produce finite Internal, External, and RecSys metrics on shared `X_eval_internal = X_pca.npy`, and lock their Pareto-valid `best_*.json` configs.
