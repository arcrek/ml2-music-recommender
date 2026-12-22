---
title: "Member 1 Execution Plan: FMA Data Integration, Cleaning, Scaling & PCA"
description: "Detailed 3-phase execution plan for Member 1 (Data & Preprocessing Lead) delivering the locked FMA data contract, Test Pass 1 suite, EDA notebook, and downstream handoff for ml2-music-recommender."
status: in-progress
priority: P1
effort: 12h
branch: member1/feat/data-prep-pca
tags: [data-prep, pca, fma, member-1, ml]
blockedBy: []
blocks: []
created: 2026-12-22
---

# Member 1 Execution Plan: FMA Data Integration, Cleaning, Scaling & PCA

## Overview & Scope Challenge

Execute Member 1's (**Data & Preprocessing Lead**) responsibilities from the master project plan ([Master Plan](../261216-0801-fma-music-rec-clustering-biclustering/plan.md), [Master Phase 1](../261216-0801-fma-music-rec-clustering-biclustering/phase-01-start.md)) to deliver the deterministic FMA dataset matrices, metadata, artist-disjoint splits, Test Pass 1 suite, and EDA notebook.

**Scope Challenge:**
- **Existing repo:** `ml2-music-recommender` (`main` @ `9e8b237`) currently contains `.gitignore`, `README.md`, the 6-phase master plan (9/9 Red-Team fixes applied, 9/9 live dataset claims verified), and `results/figures/fma_eda_overview.png`. Code directories (`src/`, `tests/`, `notebooks/`, `requirements.txt`, `data/`) have not been created yet.
- **Requested scope:** Full Member 1 ownership (Phase 1 deliverables + Test Pass 1 + team handoff + Phase 6 QA/defense support).
- **Complexity:** 6 files to create (`requirements.txt`, `src/__init__.py`, `src/config.py`, `src/data_prep.py`, `tests/test_data_prep.py`, `notebooks/01_eda_fma.ipynb`) + 9 deterministic artifacts in `data/processed/`, organized into 3 phases.
- **Selected mode:** `HOLD SCOPE` (`--fast`, auto-detected).
- **Schedule Note (P1 Urgent):** Master plan targeted Phase 1 & Test Pass 1 on 18/12; as of 22/12, Member 1's `data/processed/` contract unblocks Member 2's real-data baseline and Members 3–4's model sweeps.

## Phases

| Phase | Name | Status | Effort |
|---|---|---|---|
| 1 | [Environment, Config & Safe FMA Bootstrap](./phase-01-env-config-and-bootstrap.md) | Completed | 2h |
| 2 | [FMA Data Pipeline, Cleaning, Scaling & PCA](./phase-02-fma-data-pipeline-and-pca.md) | Completed | 6h |
| 3 | [Unit Tests (Test Pass 1), EDA Notebook & Handoff](./phase-03-tests-eda-and-handoff.md) | In Progress | 4h |

## Shared Data Contract & Extension Trace

- **9 Locked Artifacts (`data/processed/`, gitignored):**
  - Matrices (`float32`, 13,129 rows, 0 NaNs/Infs, 0 zero-var cols): `X_std_full.npy`, `X_pca.npy` (90% var), `X_bi_minmax.npy` (`[0, 1]`, ~154 cols), `X_echo_std.npy` (8 cols), `X_echo_minmax.npy` (`[0, 1]`, 8 cols).
  - Metadata & Splits: `feature_names_bi.json`, `tracks_meta.parquet` (11 columns: `row_idx`, `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo`, `genre_top`, `is_labeled`, `split`), `query_indices.json` (`val_queries`: 886, `test_queries`: 849, artist-disjoint native FMA splits, `seed: 42`), `data_manifest.json` (counts, PCA stats, dropped cols, shapes, `raw_csv_sha256`, `artifacts_sha256`).
- **Extension Trace:** Swapping FMA for another audio-metadata dataset (e.g., Spotify Tracks 114K) changes only `src/data_prep.py`; the `data/processed/` file contract, `src/evaluate.py`, and Phases 2–6 remain untouched, enforced by schema assertions in `tests/test_data_prep.py`.

## Success Criteria

- [x] `python -m src.data_prep --seed 42` deterministically generates all 9 `data/processed/` artifacts under 1.5 GB peak RAM.
- [x] `pytest -v tests/test_data_prep.py` passes 100% (**Test Pass 1**), verifying 0 NaNs/Infs, 0 zero-variance cols post-clip, strict `[0.0, 1.0]` bounds, artist-disjoint `val_queries`/`test_queries`, and SHA-256 manifest match.
- [x] `notebooks/01_eda_fma.ipynb` runs cleanly end-to-end via "Restart & Run All" on Colab Pro.
- [x] Branch `member1/feat/data-prep-pca` pushed with zero raw/processed data files tracked by git, unblocking Members 2, 3, and 4.

<!-- slug: member1-data-prep-pca -->
