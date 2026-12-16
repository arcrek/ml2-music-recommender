---
phase: 1
title: "Phase 1: FMA Data Integration, Cleaning, Scaling & PCA"
status: todo
priority: P1
effort: 3d
dependencies: []
owner: "Member 1"
deadline: "2026-12-18"
---

# Phase 1: FMA Data Integration, Cleaning, Scaling & PCA

## Goal

Build the clean, deterministic FMA feature matrices (`X_std_full`, `X_pca`, `X_bi_minmax`, `X_echo_std`, `X_echo_minmax`), canonical track metadata (including raw `tempo` and `artist_id`), native artist-grouped FMA validation/test query splits, and SHA-256 data manifest from `fma_metadata.zip` by **18/12 (Test Pass 1)**.

## Verified Data Evidence (Scouted 2026-12-16)

- Local archive verified: `fma_metadata.zip` (358,412,441 bytes, SHA-1: `f0df49ffe5f2a6008d7dc83c6915b31835dfe733`).
- 3-way intersection (`tracks.csv` ∩ `echonest.csv` ∩ `features.csv`): **13,129 tracks**, **9,355 labeled** across **12 `genre_top`** classes (`Rock` 3,892, `Electronic` 2,170, `Hip-Hop` 910, `Folk` 874, `Old-Time / Historic` 357, `Pop` 346, `Classical` 265, `Jazz` 241, `International` 133, `Instrumental` 84, `Blues` 66, `Experimental` 17) and **3,774 unlabeled (28.7%)**.
- <!-- Red-Team Fix #2 --> Native FMA artist-grouped split `('set', 'split')` on the 9,355 labeled tracks: **7,620 `training` / 886 `validation` / 849 `test`** (100% artist-disjoint, eliminating the 89% shared-artist leakage of track-level splitting).
- <!-- Red-Team Fix #1 --> `audio_features` (8 EchoNest cols) and `features.csv` (518 `librosa` cols): **0 NaNs, 0 Infs**, **1 zero-variance col before clipping** → **24 zero-variance cols after 1%–99% quantile clipping** (`chroma_cqt/max` and `chroma_stft/max` collapse to constant `1.0`). Clipping MUST happen **before** dropping `std == 0`.

## Files to Create / Modify

- Create: `.gitignore` (excludes `data/raw/`, `data/processed/`, `fma_metadata.zip`, `.env`, `__pycache__/`, `.ipynb_checkpoints/`)
- Create: `requirements.txt` (exact pinned compatible versions: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pyarrow`, `pytest`)
- Create: `src/__init__.py`
- Create: `src/config.py` (`SEED = 42`, `FMA_ZIP_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"`, `FMA_ZIP_SHA1`, `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `RESULTS_DIR`, and `colab_bootstrap()` which downloads/extracts allowlisted CSVs if absent on a fresh Colab Pro runtime)
- Create: `src/data_prep.py` (allowlist-only Zip-Slip-safe extractor using `os.path.commonpath`, SHA-256 verification of the 3 extracted CSVs, chunked `features.csv` loader, clip→drop-zero-var→drop-high-corr pipeline, scaling, PCA 90% variance, native FMA query split, SHA-256 manifest)
- Create: `tests/test_data_prep.py` (verifies shapes, 0 NaNs/Infs, `[0, 1]` bounds on `X_bi_minmax` & `X_echo_minmax`, **0 zero-variance cols post-clip**, artist-disjoint `val_queries`/`test_queries`, canonical `tracks_meta.parquet` columns, and `genre_top` excluded from all `X_*.npy`)
- Create: `notebooks/01_eda_fma.ipynb` (Colab-ready EDA: genre imbalance, BPM boxplot, correlation matrix, PCA scree plot + 2D scatter)
- Output Artifacts (`data/processed/`, generated deterministically):
  - `X_std_full.npy` (`float32`, clipped → zero-var & `|r|>0.95` filtered → `StandardScaler`)
  - `X_pca.npy` (`float32`, PCA retaining 90% variance, `random_state=42`)
  - `X_bi_minmax.npy` (`float32`, strictly in `[0, 1]`, 8 EchoNest + filtered `librosa mean/std`)
  - `X_echo_std.npy` (`float32`, 8 EchoNest features standardized, for Phase 5 ablation)
  - <!-- Red-Team Fix #4 --> `X_echo_minmax.npy` (`float32`, strictly in `[0, 1]`, 8 EchoNest features for Bi-clustering Phase 5 ablation)
  - `feature_names_bi.json` (ordered human-readable column names for `X_bi_minmax.npy`)
  - <!-- Red-Team Fix #6 --> `tracks_meta.parquet` (canonical columns: `row_idx`, `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo`, `genre_top`, `is_labeled`, `split`)
  - `query_indices.json` (`val_queries`: 886 FMA native `validation` labeled row indices; `test_queries`: 849 FMA native `test` labeled row indices; `seed: 42`)
  - `data_manifest.json` (counts, PCA `n_components` & explained variance, dropped columns, SHA-256 digests of both raw CSVs and processed artifacts)

## Requirements

- [ ] <!-- Red-Team Fix #7 --> `extract_fma_zip()` uses `os.path.commonpath` Zip-Slip guard, extracts ONLY allowlisted files (`fma_metadata/tracks.csv`, `fma_metadata/echonest.csv`, `fma_metadata/features.csv` — never `not_found.pickle`), and records/verifies SHA-256 digests of the 3 extracted CSVs directly.
- [ ] `features.csv` is read in chunks (`chunksize=20000`) filtering to EchoNest `track_id`s so peak RAM stays under 1.5 GB on Colab Pro.
- [ ] <!-- Red-Team Fix #1 --> Cleaning executes strictly in order: **(1) 1%–99% quantile clip → (2) drop ALL zero-variance columns (`std == 0`, catching all 24 constant cols) → (3) drop redundant columns (`|r| > 0.95`)**.
- [ ] `X_bi_minmax.npy` and `X_echo_minmax.npy` are strictly in `[0.0, 1.0]` (`float32`) with 0 NaNs/Infs.
- [ ] `genre_top` is stored **only** in `tracks_meta.parquet` and NEVER included in any `X_*.npy`; raw `tempo` (BPM) is stored in `tracks_meta.parquet` for display.
- [ ] <!-- Red-Team Fix #2 --> `val_queries` (886) and `test_queries` (849) come from FMA's native artist-grouped `('set', 'split')` on labeled tracks (`set(val_artists) & set(test_artists) == set()`).

## Implementation Steps

1. Create project folder structure, `.gitignore`, `requirements.txt` (with `pyarrow`), and `src/config.py` (including `colab_bootstrap()`).
2. Implement `src/data_prep.py` with allowlist extraction, CSV SHA-256 check, and chunked loading on the 13,129-track intersection.
3. Implement cleaning in exact order: 1%–99% clip → drop `std == 0` → drop `|r| > 0.95`; build `X_std_full`, `X_pca` (`n_components=0.90, svd_solver="full", random_state=42`), `X_bi_minmax`, `X_echo_std`, and `X_echo_minmax`.
4. Extract canonical `tracks_meta.parquet` (with `artist_id`, raw `tempo`, and `split`) and `query_indices.json` from `('set', 'split')`.
5. Save all artifacts + `data_manifest.json` (SHA-256 manifest).
6. Write `tests/test_data_prep.py` and `notebooks/01_eda_fma.ipynb`.

## Todo

- [ ] Create repo scaffold, `.gitignore`, `requirements.txt`, and `src/config.py`
- [ ] Implement `src/data_prep.py` and run `python -m src.data_prep`
- [ ] Write and pass `tests/test_data_prep.py` (**Test Pass 1 — 18/12**)
- [ ] Create and run `notebooks/01_eda_fma.ipynb` on Colab Pro

## Verification (Test Pass 1 — 18/12)

```bash
python -m src.data_prep --seed 42
pytest -v tests/test_data_prep.py
```

## Success Criteria

- `pytest -v tests/test_data_prep.py` passes 100% by 18/12 with 0 NaNs/Infs, 0 zero-variance cols post-clip, artist-disjoint native FMA splits, and verified SHA-256 manifest.
