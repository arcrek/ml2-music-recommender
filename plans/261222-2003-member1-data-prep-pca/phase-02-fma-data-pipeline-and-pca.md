---
phase: 2
title: "Phase 2: FMA Data Pipeline, Cleaning, Scaling & PCA"
status: completed
priority: P1
effort: "6h"
dependencies: [1]
---

# Phase 2: FMA Data Pipeline, Cleaning, Scaling & PCA

## Goal

Implement `src/data_prep.py` (`python -m src.data_prep --seed 42`) to build all 9 deterministic artifacts in `data/processed/` honoring all Red-Team fixes (#1, #2, #3, #4, #6, #7) with peak RAM under 1.5 GB.

## Files to Create / Output

- Create: `src/data_prep.py`
- Generated Output Artifacts (`data/processed/`, gitignored):
  1. `X_std_full.npy` (`float32`, `(13129, F_full)`)
  2. `X_pca.npy` (`float32`, `(13129, D_pca)`, PCA 90% variance, `svd_solver="full"`, `random_state=42`)
  3. `X_bi_minmax.npy` (`float32`, `(13129, ~154)`, strictly `[0.0, 1.0]`, 8 EchoNest + kept `librosa mean/std`)
  4. `X_echo_std.npy` (`float32`, `(13129, 8)`)
  5. `X_echo_minmax.npy` (`float32`, `(13129, 8)`, strictly `[0.0, 1.0]`)
  6. `feature_names_bi.json` (ordered human-readable names matching `X_bi_minmax.shape[1]`)
  7. `tracks_meta.parquet` (11 canonical columns: `row_idx`, `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo`, `genre_top`, `is_labeled`, `split`)
  8. `query_indices.json` (`{"val_queries": [...886 ints...], "test_queries": [...849 ints...], "seed": 42}`)
  9. `data_manifest.json` (`seed`, `n_tracks`, `n_labeled`, `n_unlabeled`, `n_val_queries`, `n_test_queries`, `n_genres`, `pca_n_components`, `pca_explained_variance_ratio_sum`, `dropped_zero_var_cols`, `dropped_high_corr_cols`, `shapes`, `raw_csv_sha256`, `artifacts_sha256`)

## Key Technical Guardrails & Pitfalls

1. **Multi-index CSV Loading & Chunked `features.csv` (< 1.5 GB RAM):**
   - `tracks.csv` (`header=[0, 1]`, `index_col=0`): extract `('track', 'title')`, `('artist', 'name')`, `('artist', 'id')`, `('album', 'title')`, `('track', 'listens')`, `('track', 'genre_top')`, `('set', 'split')`.
   - `echonest.csv` (`header=[0, 1, 2]`, `index_col=0`): extract the 8 columns under `('echonest', 'audio_features', *)`: `acousticness`, `danceability`, `energy`, `instrumentalness`, `liveness`, `speechiness`, `tempo`, `valence`. Preserve raw `tempo` (BPM) **before** clipping/scaling for `tracks_meta.parquet`.
   - `features.csv` (`header=[0, 1, 2]`, `index_col=0`, `chunksize=20000`): filter each chunk immediately to `tracks ∩ echonest` track IDs and cast to `float32`. **Pitfall guard:** FMA's multi-index CSVs include an extra `track_id` sentinel row right under headers; coerce/drop non-numeric index rows cleanly so chunked reading never fails across pandas versions.
   - Sort 3-way intersection `common_ids` ascending; assert `len(common_ids) == 13129`, `518` librosa + `8` EchoNest = `526` raw columns, and `0` NaNs/Infs.
2. **Column Priority Order & Exact Cleaning Sequence (Red-Team Fix #1):**
   - Order columns deterministically **before** pruning: `[8 EchoNest cols] + [librosa mean & std cols] + [remaining librosa stats: median, min, max, skew, kurtosis]` so interpretable EchoNest (`tempo`, `instrumentalness`) and `mean`/`std` features are retained over redundant `min`/`max`/`skew`/`kurtosis` columns during `|r| > 0.95` pruning.
   - Execute strictly in order:
     1. **1%–99% quantile clip** per column.
     2. **Drop ALL zero-variance columns** (`std == 0` **after** clipping — catches all 24 constant columns including the 23 `chroma_*/max` columns that collapse to `1.0`). Assert `(X.std(axis=0) > 0).all()`.
     3. **Drop redundant columns (`|r| > 0.95`)** using upper-triangle greedy pruning respecting the priority column order.
   - **Never** include `genre_top` in any numeric `X_*.npy` matrix.
3. **Feature Scaling, PCA & Strict `[0, 1]` Guard (Red-Team Fix #4):**
   - `X_std_full`: `StandardScaler()` → `float32`.
   - `X_pca`: `PCA(n_components=0.90, svd_solver="full", random_state=42)` on `X_std_full` → `float32`.
   - `X_bi_minmax`: select `[kept EchoNest] + [kept librosa mean/std]` (~154 cols) from the cleaned post-corr table → `MinMaxScaler((0, 1))` → `np.clip(..., 0.0, 1.0).astype(np.float32)` (prevents float32 rounding artifacts like `-1e-8` from triggering Member 4's strict `ValueError` negative guard). Save exact ordered names to `feature_names_bi.json`.
   - `X_echo_std` & `X_echo_minmax`: 1%–99% clipped 8 EchoNest cols → `StandardScaler()` and `MinMaxScaler((0, 1))` + `np.clip(..., 0.0, 1.0)` → `float32`.
4. **Canonical Metadata, Native Artist-Disjoint Splits & SHA-256 Manifest (Red-Team Fixes #2, #3, #6, #7):**
   - `tracks_meta.parquet`: exact 11 columns (`row_idx` int32 `0..13128`, `track_id` int64, `title` str, `artist` str, `artist_id` int64, `album` str, `listens` int64, `tempo` float32 raw BPM, `genre_top` nullable str, `is_labeled` bool, `split` str), saved via `pyarrow` with `index=False`. Verify `9,355` labeled (12 genres) and `3,774` unlabeled.
   - `query_indices.json`: derived from FMA's native `('set', 'split')` on labeled rows (`is_labeled == True`): `val_queries` (`split == "validation"`, 886), `test_queries` (`split == "test"`, 849), `seed: 42`. Assert `set(val_artists) & set(test_artists) == set()` and `7,620` labeled `training` rows.
   - `data_manifest.json`: record counts, PCA components & explained variance sum, dropped column lists, array shapes, `raw_csv_sha256`, and `artifacts_sha256`.

## Tasks & Steps

1. Implement helper functions in `src/data_prep.py`: `compute_sha256`, `load_tracks_metadata`, `load_echonest_features`, `load_librosa_features_chunked`.
2. Implement `clean_and_prune_features` (clip → drop `std == 0` → priority-ordered `|r| > 0.95` filter) and `build_feature_matrices` (`X_std_full`, `X_pca`, `X_bi_minmax`, `X_echo_std`, `X_echo_minmax`).
3. Implement `build_metadata_and_splits` (`tracks_meta.parquet`, `query_indices.json`) with artist-disjointness assertion.
4. Implement CLI (`argparse`: `--seed`, `--raw-dir`, `--out-dir`, `--zip-path`, `--skip-download`) and manifest writer (`data_manifest.json`).
5. Run `python -m src.data_prep --seed 42` and verify all 9 output artifacts.

## Todo

- [x] Implement loaders (`tracks.csv`, `echonest.csv`, chunked `features.csv`) in `src/data_prep.py`
- [x] Implement exact cleaning order (`clip -> drop std==0 -> drop |r|>0.95`) and matrix/PCA builders
- [x] Implement `tracks_meta.parquet`, artist-disjoint `query_indices.json`, and `data_manifest.json`
- [x] Run `python -m src.data_prep --seed 42` and confirm 9 artifacts + SHA-256 manifest

## Verification

```bash
python -m src.data_prep --seed 42
python -c "
import json, numpy as np, pandas as pd
m = json.load(open('data/processed/data_manifest.json'))
q = json.load(open('data/processed/query_indices.json'))
meta = pd.read_parquet('data/processed/tracks_meta.parquet')
for name in ['X_std_full', 'X_pca', 'X_bi_minmax', 'X_echo_std', 'X_echo_minmax']:
    arr = np.load(f'data/processed/{name}.npy')
    assert arr.shape[0] == 13129 and arr.dtype == np.float32
    assert np.isfinite(arr).all() and (arr.std(axis=0) > 0).all()
    if 'minmax' in name:
        assert arr.min() >= 0.0 and arr.max() <= 1.0
val_a = set(meta.loc[q['val_queries'], 'artist_id'])
test_a = set(meta.loc[q['test_queries'], 'artist_id'])
assert len(q['val_queries']) == 886 and len(q['test_queries']) == 849 and (val_a & test_a) == set()
print('DATA PREP OK:', m['shapes'], 'PCA var:', round(m['pca_explained_variance_ratio_sum'], 4))
"
```
