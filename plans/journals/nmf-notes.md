# Soft Bi-clustering (NMF) Notes
Files: `src/models/biclustering.py`, `tests/test_biclustering.py`, `notebooks/03_biclustering_nmf.ipynb`, `results/val_biclustering.csv`, `results/best_biclustering.json`, `results/figures/nmf_soft_biclustering_analysis.png`

## Model Setup
- `NMFSoftBiclusteringRecommender` inherits `BaseRecommender` and fits on `X_bi_minmax.npy` (13,129 x 155, values in `[0, 1]`).
- Factorizes `X ~= W @ H` with `sklearn.decomposition.NMF` (`init="nndsvda"`, fallback `"random"` when `n_components > min(X.shape)`, `solver="cd"`, `beta_loss="frobenius"`, `alpha_W=0.01`, `alpha_H="same"`, `max_iter=300`, `random_state=42`).
- Rejects negative inputs with `ValueError("Bi-clustering requires non-negative X")` and pads only zero-sum rows/columns with `1e-8`.
- Exposes `W_` (`float32`), `H_` (`float32`), `labels_ = argmax(W_, axis=1)`, and `get_bicluster_profile()`.
- Ranks Top-10 candidates by cosine similarity on L2-normalized `W_` inside the query's primary bicluster, falling back to nearest centroids when fewer than 10 valid tracks exist (including `exclude_same_artist=True`).

## Validation Results (`val_queries`, 886 tracks)
Baseline on `bi_minmax`: `genre_precision@10 = 0.5293`, `artist_excl_genre_p10 = 0.4650`, `query_ms = 0.3781 ms` (Pareto limit `0.25x = 0.0945 ms`, `coverage@10 >= 0.30`).

| K | Active | P@10 | Artist-Excl P@10 | ARI | Coverage@10 | Fit (s) | Query (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 0.4126 | 0.3942 | 0.0708 | 0.451 | 0.61 | 0.0794 |
| 12 | 12 | 0.4158 | 0.3923 | 0.0512 | 0.439 | 0.72 | 0.0676 |
| 16 | 16 | 0.4273 | 0.3985 | 0.0469 | 0.428 | 0.89 | 0.0715 |
| 24 (best) | 21 | 0.4584 | 0.4262 | 0.0399 | 0.425 | 0.89 | 0.0305 |
| 36 | 28 | 0.4520 | 0.4165 | 0.0657 | 0.418 | 1.20 | 0.0398 |

Selected config in `results/best_biclustering.json`: `n_components = 24`, `alpha_W = 0.01`, `max_iter = 300`, `random_state = 42` (`0.0305 ms/track`, ~12.4x faster than Cosine KNN on `bi_minmax`).

## Overlapping Cluster Observations
- With `alpha_W = 0.01`, 21 of 24 components stay active (3 pruned to zero).
- At threshold `2/K = 0.0833`, 98.7% of tracks belong to at least 2 soft biclusters (avg 4.11 active clusters/track, mean normalized entropy 0.814).
- Example feature groups: C9 (`spectral_centroid_mean_01`, `spectral_bandwidth_mean_01`, `zcr_mean_01`, `echo_energy`), C10 (`echo_instrumentalness`, `chroma_cens_mean_02`, `chroma_cqt_mean_02`), C23 (`chroma_cqt_mean_07/08`, `echo_valence`).
- Genre overlap: `Classical` and `Folk` share `C16`; `Old-Time / Historic` loads on `C1`/`C19`; `Hip-Hop` and `Electronic` share `C7`.
- Sample Top-10 checks (`exclude_same_artist=True`): Rock seed 8/10 Rock, Classical seed 7/10 Classical (+ 2 Folk), Electronic seed 4/10 Electronic (+ 3 Hip-Hop).
