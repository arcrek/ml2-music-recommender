---
phase: 3
title: "Phase 3: Unit Tests (Test Pass 1), EDA Notebook & Handoff"
status: in-progress
priority: P1
effort: "4h"
dependencies: [2]
---

# Phase 3: Unit Tests (Test Pass 1), EDA Notebook & Handoff

## Goal

Pass **Test Pass 1** via comprehensive unit & data-contract tests (`tests/test_data_prep.py`), deliver a Colab-ready `notebooks/01_eda_fma.ipynb`, hand off the frozen contract to Members 2–4, and document Member 1's Phase 6 QA/Defense obligations.

## Files to Create

- Create: `tests/test_data_prep.py`
- Create: `notebooks/01_eda_fma.ipynb`

## Detailed Specifications

### 1. `tests/test_data_prep.py`
Include both **fast synthetic unit tests** (no raw zip required) and **real `data/processed/` contract tests**:
- **Synthetic Unit Tests:**
  - Zip-Slip guard: archive entry containing `../escape.csv` raises `ValueError` and writes nothing outside `dest_dir`.
  - Allowlist enforcement: archive containing `fma_metadata/not_found.pickle` alongside allowlisted CSVs skips `not_found.pickle`.
  - Cleaning order test: synthetic column with non-zero variance before clipping that collapses to constant after 1%–99% quantile clipping is dropped (`std > 0` post-cleaning).
  - Priority correlation pruning: EchoNest feature is preserved over a synthetic `|r| > 0.95` redundant librosa column.
  - Strict `[0.0, 1.0]` `float32` bounds check on MinMax helper output.
- **Data Contract Tests (on `data/processed/`):**
  - All 9 expected files exist; `data_manifest.json` `artifacts_sha256` digests match current disk bytes.
  - Shapes & dtypes: all 5 `.npy` files have `13,129` rows, `dtype == np.float32`, `X_echo_std`/`X_echo_minmax` width `8`, `len(feature_names_bi) == X_bi_minmax.shape[1]`.
  - Numerical sanity: 0 NaNs, 0 Infs, 0 zero-variance columns across all 5 matrices; `X_bi_minmax` and `X_echo_minmax` strictly in `[0.0, 1.0]`.
  - PCA explained variance ratio sum `>= 0.90`.
  - `tracks_meta.parquet`: exact 11 canonical columns (`row_idx`, `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo`, `genre_top`, `is_labeled`, `split`), `9,355` labeled across `12` genres, `3,774` unlabeled, non-null `artist_id`, positive raw `tempo`.
  - `query_indices.json`: `len(val_queries) == 886`, `len(test_queries) == 849`, all queries have `is_labeled == True`, disjoint query indices, and `set(val_artists) & set(test_artists) == set()`.
  - Leak check: `"genre_top"` never appears in `feature_names_bi.json` or any numeric matrix.

### 2. `notebooks/01_eda_fma.ipynb` (Colab Pro "Restart & Run All" Ready)
- **Bootstrap:** On Colab, clone the pinned preprocessing revision if the checkout is absent and install dependencies before project imports. Run `colab_bootstrap()`, validate the seed and all eight SHA-256 digests, and rebuild and recheck invalid processed data before loading.
- **Section 1 (Dataset Funnel & Splits):** Verify `106,574 → 13,129` intersection, `9,355` labeled / `3,774` unlabeled (`28.7%`), and artist-disjoint native FMA splits (`7,620 training / 886 validation / 849 test`).
- **Section 2 (Genre Imbalance):** Bar chart of 12 `genre_top` classes highlighting dominance (`Rock` 3,892) and tail (`Experimental` 17).
- **Section 3 (Audio/BPM Distributions):** Boxplots of raw `tempo` (BPM) and `instrumentalness` across genres from `tracks_meta.parquet`.
- **Section 4 (Correlation & Cleaning Funnel):** EchoNest 8×8 correlation heatmap + funnel counts (`526 raw → 24 post-clip zero-var dropped → |r|>0.95 dropped → X_std_full & X_bi_minmax dims`).
- **Section 5 (PCA Analysis):** Cumulative explained variance scree plot marking the `90%` threshold + 2D PCA scatter colored by top genres.
- **Export:** Save EDA figures at 300 DPI to `src.config.FIGURES_DIR` (`results/figures/`).

### 3. Team Handoff & Phase 6 Obligations
- **Git Workflow:** Commit Member 1 work on branch `member1/feat/data-prep-pca` (verify `git status` shows **zero** files under `data/raw/`, `data/processed/`, or `*.zip`) and push/PR to `main`.
- **Downstream Coordination:**
  - **Member 2:** Confirm `data_manifest.json` keys (`artifacts_sha256`, `raw_csv_sha256`) match `verify_data_manifest()` in `src/models/base.py`; unblock Test Pass 1 real-data Cosine KNN baseline.
  - **Members 3 & 4:** Hand off `X_pca.npy`, `X_std_full.npy`, `X_bi_minmax.npy`, `feature_names_bi.json`, `tracks_meta.parquet`, and `query_indices.json` so Phases 3 & 4 can run immediately.
  - **Member 6 (Phase 6 — 26/12 to 28/12):** Support **Test Pass 3** by verifying `colab_bootstrap()` + `01_eda_fma.ipynb` pass "Restart & Run All" on a fresh Colab Pro runtime; prepare Member 1 defense Q&A ("Why 13,129 tracks?", "Why 9,355 labeled vs 3,774 unlabeled?", "Why clip 1%–99% before `std == 0`?", "Why native FMA artist-grouped splits?").

## Tasks & Steps

1. Write `tests/test_data_prep.py` covering both synthetic unit tests and `data/processed/` contract checks.
2. Run `pytest -v tests/test_data_prep.py` (**Test Pass 1**).
3. Build `notebooks/01_eda_fma.ipynb` and verify clean top-to-bottom execution.
4. Check `git status`, push branch `member1/feat/data-prep-pca`, and notify Members 2, 3, and 4.

## Todo

- [x] Write and pass `tests/test_data_prep.py` (**Test Pass 1**)
- [x] Build and run `notebooks/01_eda_fma.ipynb` ("Restart & Run All" clean)
- [x] Verify `git status` (no data/zip files staged) and push `member1/feat/data-prep-pca`
- [ ] Coordinate manifest schema with Member 2 and unblock Members 3 & 4

## Verification (Test Pass 1)

```bash
python -m src.data_prep --seed 42
pytest -v tests/test_data_prep.py
git status
```

## Success Criteria

- `pytest -v tests/test_data_prep.py` passes 100% with zero warnings on contract invariants.
- `notebooks/01_eda_fma.ipynb` runs end-to-end without manual intervention.
- Clean Git branch pushed without raw/processed binary bloat, unblocking the entire team.
