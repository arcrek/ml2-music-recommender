# Spectral Bi-clustering Notes — Member 4 (Phase 4)

**Date:** 2026-12-25  
**Scope:** `src/models/biclustering.py`, `tests/test_biclustering.py`, `notebooks/03_biclustering.ipynb`, `results/val_biclustering.csv`, `results/best_biclustering.json`, `results/figures/biclustering_val_tradeoffs.png`

---

## 1. Model Setup & Guardrails

Both hard bi-clustering models inherit `BaseRecommender` (`src/models/base.py`), fit on `X_bi_minmax.npy` (`13,129 × 155`, values in `[0, 1]`), and preserve PR #5's `NMFSoftBiclusteringRecommender` untouched:

1. **`SpectralBiclusteringRecommender`** (`n_row_clusters=16, n_col_clusters=6, method="scale", n_init=10, random_state=42`):
   - Enforces `method="scale"` (explicitly rejects `method="log"`).
   - Dynamically sets `n_components = min(max(n_row_clusters, n_col_clusters), min(X.shape) - 1)` and `n_best = max(3, min(n_components // 2, 12))` (clamped to `n_components`).
2. **`SpectralCoclusteringRecommender`** (`n_clusters=12, n_init=10, random_state=42`):
   - Block-diagonal spectral co-clustering pairing row-clusters with matched column-clusters.
3. **Shared Guardrails & Subspace Ranking:**
   - Rejects any negative matrix with `ValueError("Bi-clustering requires non-negative X")` (never silently clips); adds `+ 1e-8` only to zero-sum rows or columns.
   - Computes discriminative feature weights per non-empty row-cluster $r$:
     $$w_f^{(r)} = \max\bigl(0,\; \mu_f^{(r)} - \mu_f^{\text{global}}\bigr) + 10^{-3}$$
   - Precomputes L2-normalized weighted cluster matrices for fast batched cosine search (`~0.05 ms/track`). If a row-cluster has fewer than $k$ eligible tracks (e.g., under `exclude_same_artist=True` or empty/tiny clusters), expands to nearest non-empty row-clusters ranked by cosine similarity of mean profiles $\mu^{(r)}$.
   - Exposes `row_labels_`, `column_labels_`, and `get_bicluster_profile(b_idx, feature_names, top_features=8)` for Phase 5 `bicluster_export.npz` and interpretability plots.

---

## 2. `SpectralCoclustering` Matched-Column Boost Ablation (`val_queries`)

Before locking `SpectralCoclusteringRecommender`, we ablated multiplying matched column-cluster weights (`column_labels_ == r`) by `matched_col_boost ∈ {1.0, 1.5, 2.0}`:

| `k` | `boost=1.0` P@10 / ExclArt | `boost=1.5` P@10 / ExclArt | `boost=2.0` P@10 / ExclArt |
|---:|---:|---:|---:|
| 8 | 0.4576 / 0.4158 | 0.4565 / 0.4166 | 0.4520 / 0.4142 |
| 12 | **0.4810** / 0.4386 | 0.4747 / 0.4353 | 0.4725 / 0.4327 |
| 16 | 0.4791 / **0.4448** | 0.4749 / 0.4412 | 0.4721 / 0.4380 |
| 24 | 0.4525 / 0.4191 | 0.4486 / 0.4158 | 0.4473 / 0.4155 |
| 36 | 0.4439 / 0.4139 | 0.4445 / 0.4121 | 0.4426 / 0.4113 |

**Decision:** Locked `matched_col_boost = 1.0` (pure plan formula). Because $\mu_f^{(r)} - \mu_f^{\text{global}}$ already isolates features elevated in row-cluster $r$, extra column amplification over-concentrates similarity on narrow feature subsets and lowers generalization.

---

## 3. Validation Results (`val_queries`, 886 tracks)

Baseline on `bi_minmax`: `P@10 = 0.5293`, `ExclArt P@10 = 0.4650`, `query_ms = 0.3781 ms` (Pareto ceiling `0.25× = 0.0945 ms`, `Coverage@10 >= 0.30`).

| Model | `(n_row, n_col)` | DB (PCA) | Purity | ARI | P@10 | ExclArt P@10 | Cov@10 | Fit (s) | Query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spectral_biclustering` | `(8, 4)` | 4.103 | 0.5158 | 0.1170 | 0.4634 | 0.4177 | 0.353 | 5.85 | 0.0521 |
| **`spectral_biclustering` (best)** | **`(12, 6)`** | **4.208** | **0.5423** | **0.1127** | **0.4646** | **0.4275** | **0.356** | **2.72** | **0.0520** |
| `spectral_biclustering` | `(16, 8)` | 4.082 | 0.5474 | 0.0979 | 0.4565 | 0.4200 | 0.361 | 3.75 | 0.0502 |
| `spectral_biclustering` | `(24, 8)` | 3.955 | 0.5657 | 0.0693 | 0.4598 | 0.4249 | 0.365 | 6.65 | 0.0524 |
| `spectral_coclustering` | `(8, 8)` | 4.130 | 0.5246 | **0.1283** | 0.4576 | 0.4158 | 0.350 | 0.28 | 0.0503 |
| `spectral_coclustering` | `(12, 12)` | 4.424 | 0.5379 | 0.1039 | **0.4810** | 0.4386 | 0.355 | 0.35 | 0.0496 |
| **`spectral_coclustering` (best)** | **`(16, 16)`** | **4.574** | **0.5506** | **0.0814** | **0.4791** | **0.4448** | **0.358** | **0.43** | **0.0509** |
| `spectral_coclustering` | `(24, 24)` | 4.415 | 0.5593 | 0.0660 | 0.4525 | 0.4191 | 0.363 | 0.58 | 0.0486 |
| `spectral_coclustering` | `(36, 36)` | 4.427 | 0.5550 | 0.0425 | 0.4439 | 0.4139 | 0.371 | 0.76 | 0.0486 |
| *`nmf_soft_biclustering` (PR #5)* | *`(24, 24)`* | *4.171* | *0.4887* | *0.0399* | *0.4584* | *0.4262* | *0.425* | *1.28* | *0.0512* |

---

## 4. Key Takeaways for Report & Slides

- **Best Bi-clustering Model:** `SpectralCoclustering` (`n_clusters=16`) leads all bi-clustering models on `ExclArt P@10 = 0.4448` and `P@10 = 0.4791` while running **7.4× faster** than `bi_minmax` Cosine KNN (`0.0509` vs `0.3781 ms/track`) and fitting in `0.43 s`.
- **External Alignment vs. Coverage Trade-off:** Hard Spectral bi-clustering achieves substantially higher `Purity` (`0.54–0.55`) and `ARI` (`0.08–0.13`) than soft NMF (`Purity = 0.489`, `ARI = 0.040`), while soft NMF achieves higher catalog `Coverage@10` (`0.425` vs `0.356–0.358`).
- **Interpretable Subspaces:**
  - `SpectralCoclustering` separates high-energy Rock tracks via `echo_energy`, `chroma_cqt_mean_*`, and `mfcc_mean_01`, and separates Electronic/Hip-Hop tracks via `spectral_centroid_std_01`, `spectral_rolloff_std_01`, `spectral_bandwidth_std_01`, and `echo_danceability`.
  - `SpectralBiclustering` isolates Acoustic/Folk/Rock subgroups via `echo_acousticness`, `chroma_cens_std_*`, and `tonnetz_std_03`.
