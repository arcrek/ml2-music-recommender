---
phase: 5
title: "Phase 5: Unified Comparison, Ablations & Case Studies"
status: in-progress
priority: P1
effort: 3d
dependencies: [3, 4]
owner: "Member 5"
deadline: "2026-12-25"
---

# Phase 5: Unified Comparison, Ablations & Case Studies

## Goal

Run the single locked `test_queries` evaluation across all 7 models (including matched-space Cosine KNN ceilings on `std_full`, `pca`, and `bi_minmax`), execute the EchoNest-8 vs. EchoNest+Librosa ablation (using `X_echo_std.npy` for 1-Way/KNN and `X_echo_minmax.npy` with clamped $k$ for Bi-clustering), analyze per-genre imbalance, and generate all 5 figures + Top-10 & bicluster case studies by **25/12**.

## Files to Create / Modify

- Create: `src/run_final_eval.py` (verifies `data_manifest.json` SHA-256; evaluates `CosineKNNBaseline` on `X_std_full`, `X_pca`, and `X_bi_minmax`; loads `best_clustering.json` and `best_biclustering.json` via `load_best_config()`; evaluates all models **once** on `test_queries` using shared `X_eval_internal = X_pca.npy` and `X_eval_cosine = X_std_full.npy`; runs EchoNest-8 ablation using `X_echo_std.npy` for KNN/1-Way and `X_echo_minmax.npy` with clamped `n_components=6`, `n_col_clusters=4`, `n_clusters=8` for Bi-clustering; saves `results/test_metrics_overall.csv`, `results/test_metrics_by_genre.csv`, `results/ablation_features.csv`, and numeric-only `results/bicluster_export.npz` from `SpectralBiclusteringRecommender` (`row_labels_`, `column_labels_`) and `NMFSoftBiclusteringRecommender` (`W_`, `H_`) with `allow_pickle=False`)
- Create: `notebooks/04_final_comparison_and_cases.ipynb` (Colab-ready: renders `fig1`–`fig5` at 300 DPI + prints Top-10 recommendations using raw `tempo` BPM from `tracks_meta.parquet` for 4 diverse seed tracks across Rock, Electronic, Hip-Hop, Classical/Folk + bicluster feature heatmaps)
- Output Artifacts:
  - `results/test_metrics_overall.csv`, `results/test_metrics_by_genre.csv`, `results/ablation_features.csv`
  - `results/bicluster_export.npz` (flat numeric arrays: `biclust_row_labels`, `biclust_col_labels`, `nmf_W`, `nmf_H`)
  - `results/figures/fig1_model_comparison_3layers.png` (Internal DB/Silhouette on `X_pca` vs. External ARI/Purity vs. RecSys Genre P@10, Artist-Excl P@10 & Query Latency)
  - `results/figures/fig2_k_sensitivity_curves.png` (`n_clusters`-sweep from `val_clustering.csv` + `val_biclustering.csv`)
  - `results/figures/fig3_feature_ablation_echo_vs_librosa.png` (8 EchoNest cols vs. EchoNest+Librosa across matched spaces)
  - `results/figures/fig4_per_genre_precision_imbalance.png` (Per-genre P@10 across all 12 genres, highlighting `Experimental` $n=17$ support)
  - `results/figures/fig5_bicluster_checkerboard_heatmap.png` (Block-reordered Tracks × Top Features heatmap from `bicluster_export.npz`)

## Requirements

- [x] **Zero test-set tuning:** All hyperparameters come strictly from `results/best_clustering.json` and `results/best_biclustering.json`.
- [x] <!-- Red-Team Fix #5 --> **Matched-Space Baseline Parity:** Report `CosineKNNBaseline` on `std_full`, `pca`, and `bi_minmax` alongside all 6 clustering/bi-clustering models in `results/test_metrics_overall.csv`.
- [x] <!-- Red-Team Fix #4 --> **Safe 8-Feature Ablation:** Use `X_echo_std.npy` for Baseline/1-Way Clustering and `X_echo_minmax.npy` (with `n_components=6`, `n_col_clusters=4`, `n_clusters=8`) for Bi-clustering so `NMF` and `Spectral*` never receive negatives or $k > F$.
- [x] **Qualitative Case Study:** Display Top-10 recommendations (Track Title, Artist, Genre, raw `tempo` BPM from `tracks_meta.parquet`, Cosine Sim) for 4 fixed seed tracks (`Rock`, `Electronic`, `Hip-Hop`, `Classical`/`Folk`) under both standard and `exclude_same_artist=True` modes, plus top defining features of 4 discovered biclusters.

## Implementation Steps

1. Write `src/run_final_eval.py` and run `python -m src.run_final_eval`.
2. Build `notebooks/04_final_comparison_and_cases.ipynb` generating `fig1`–`fig5` (300 DPI) and qualitative Top-10 & bicluster tables.
3. Hand off verified CSVs and figures to Member 6 by **25/12 Evening**.

## Todo

- [x] Implement and run `src/run_final_eval.py`
- [x] Generate `fig1`–`fig5` and qualitative Top-10 + bicluster tables in `notebooks/04_final_comparison_and_cases.ipynb`
- [ ] Hand off verified CSVs and figures to Member 6 by **25/12 Evening**

Local evaluation, notebook and figures verified. [Phase 5 results and limitations](../../results/phase5_handoff.md) are ready for Member 6. Delivery and Colab QA are pending.

## Verification

```bash
python -m src.run_final_eval
python -c "
import numpy as np, pandas as pd
df = pd.read_csv('results/test_metrics_overall.csv')
assert len(df) >= 9, f'Expected >=9 rows (3 KNN spaces + 6 models), got {len(df)}'
recsys_cols = ['genre_precision@10', 'macro_genre_precision@10', 'artist_excl_genre_p10', 'same_artist_rate@10', 'unlabeled_rate@10', 'mean_cosine_sim@10', 'coverage@10', 'query_ms_per_track']
assert df[recsys_cols].notna().all().all()
clust_df = df[df['family'] != 'baseline']
assert clust_df[['davies_bouldin', 'quantization_error', 'silhouette', 'purity', 'ari', 'jaccard']].notna().all().all()
z = np.load('results/bicluster_export.npz', allow_pickle=False)
assert {'biclust_row_labels', 'biclust_col_labels', 'nmf_W', 'nmf_H'}.issubset(z.files)
print('FINAL EVAL OK — rows:', len(df))
"
```

## Success Criteria

- All 7 models (including 3 matched-space KNN baselines) evaluated cleanly on `test_queries` with zero leakage, finite metrics on their applicable layers, and all 5 figures exported at 300 DPI by **25/12**.
