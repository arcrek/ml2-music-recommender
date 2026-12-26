---
title: "FMA Music Recommendation via Clustering and Bi-clustering (16/12 – 28/12)"
description: "6-member ML2 project building and comparing Content-Based Top-10 Music Recommenders (1-Way Clustering vs. Bi-clustering vs. Cosine KNN Baseline) on FMA (13,129 tracks, BPM + audio/instrument features + 12 genres) from Dec 16 to Dec 28 with 3 formal test passes."
status: pending
priority: P1
effort: 13d
tags: [ml, recommender-systems, clustering, biclustering, fma, music]
blockedBy: []
blocks: []
created: 2026-12-16
---

# FMA Music Recommendation via Clustering and Bi-clustering (16/12 – 28/12)

## Overview & Locked Scope

Build, test, and document a Content-Based Top-10 Music Recommendation study on **FMA (`fma_metadata.zip`)** comparing **1-Way Clustering** (K-Means, MiniBatchKMeans, AHC) and **Bi-clustering** (`SpectralBiclustering`, `SpectralCoclustering`, Soft `NMF`) against a **Matched-Space Brute-Force Cosine KNN Baseline**, aligned with Prof. Nhat-Quang Doan's ML2 lectures (*DM 2, DM 2.5, DM 3 PCA/SVD, DM3 Clustering*).

- **In-Scope (Locked):**
  - **Dataset:** Verified 3-way intersection `tracks.csv` ∩ `echonest.csv` ∩ `features.csv` = **13,129 tracks** (**9,355 labeled** across **12 `genre_top`** genres; 3,774 unlabeled; 8 EchoNest features incl. BPM `tempo` & `instrumentalness` + 518 `librosa` timbre/spectral features), using FMA's native artist-grouped `('set', 'split')` (**886 val / 849 test labeled queries**, 100% artist-disjoint).
  - **Data Mining Pipeline:** 1%–99% outlier clipping → drop ALL zero-variance cols (`std == 0`) → drop redundant cols (`|r| > 0.95`) → `StandardScaler` & `MinMaxScaler([0, 1])` → **PCA** (90% variance) + ~154-col interpretable feature matrix (`X_bi_minmax.npy`) for Bi-clustering + `X_echo_std.npy` & `X_echo_minmax.npy` for 8-feature ablation.
  - **7 Models:** Cosine KNN Baseline (evaluated on `std_full`, `pca`, and `bi_minmax`), K-Means, MiniBatchKMeans, AHC (`ward` on PCA & `average` cosine), `SpectralBiclustering`, `SpectralCoclustering`, Soft `NMF` Bi-clustering.
  - **3-Layer Evaluation:**
    - Internal (on shared `X_eval = X_pca.npy`): *Davies-Bouldin, Intra-class variance / Quantization Error, Silhouette*
    - External (on 9,355 labeled tracks): *Purity/Accuracy, Rand Index, ARI, Jaccard*
    - RecSys (on artist-disjoint `val_queries` / `test_queries`): *Genre Precision@10 (over labeled candidates + `unlabeled_rate@10`), Macro Genre Precision@10 (11 genres with $n \ge 50$, `Experimental` $n=17$ reported separately), `same_artist_rate@10` + artist-excluded P@10, Mean Cosine Sim@10 (in `X_std_full`), Coverage@10, Query Latency ms*.
  - **Deliverables:** Modular `src/` + `tests/`, reproducible Colab Pro notebooks (`01`–`04`), final report (`report/final_report.md`), and presentation slides.
- **Out-of-Scope (Locked):** Raw MP3 processing, Deep Learning/GNNs, web UI/deployment, external user-rating scraping, and using `genre_top` as an input feature during clustering.

## Schedule, 6-Member Ownership & 3 Test Passes (16/12 → 28/12)

<!-- Red-Team Fix #9: Member 6 drafts static report/slide sections on 21-24/12 in parallel with Phases 3-5 -->
```mermaid
flowchart LR
    P1["Phase 1: Data & PCA<br/>Member 1 (16-18/12)"] --> TP1{"TEST PASS 1<br/>18/12 Evening"}
    P2["Phase 2: Eval & Baseline<br/>Member 2 (16-18/12)"] --> TP1
    TP1 --> P3["Phase 3: 1-Way Clustering<br/>Member 3 (19-22/12)"]
    TP1 --> P4["Phase 4: Bi-clustering<br/>Member 4 (19-22/12)"]
    P3 --> TP2{"TEST PASS 2<br/>22/12 Evening"}
    P4 --> TP2
    TP2 --> P5["Phase 5: Ablations & Cases<br/>Member 5 (23-25/12)"]
    P5 --> P6["Phase 6: Report, Slides & QA<br/>Member 6 (21-24/12 Draft)<br/>+ All (25-28/12 Finalize)"]
    P6 --> TP3{"TEST PASS 3<br/>26/12 QA & Dry-Run<br/>27/12 Freeze | 28/12 Submit"}
```

## Phases

| # | Phase | Owner | Dates | Status |
|---|---|---|---|---|
| 1 | [FMA Data Integration, Cleaning, Scaling & PCA](./phase-01-start.md) | Member 1 | 16/12 – 18/12 | Pending |
| 2 | [3-Layer Evaluation Harness & Cosine KNN Baseline](./phase-02-eval-harness-and-baseline.md) | Member 2 | 16/12 – 18/12 | Pending |
| 3 | [1-Way Clustering Recommenders](./phase-03-one-way-clustering.md) | Member 3 | 19/12 – 22/12 | Pending |
| 4 | [Bi-clustering Recommenders](./phase-04-biclustering.md) | Member 4 | 19/12 – 22/12 | Pending |
| 5 | [Unified Comparison, Ablations & Case Studies](./phase-05-unified-ablations-and-case-studies.md) | Member 5 | 23/12 – 25/12 | [Local results ready](../../results/phase5_handoff.md), handoff pending |
| 6 | [Report, Slides, Test Pass 3 & Submission Freeze](./phase-06-report-slides-and-qa-freeze.md) | Member 6 + All | 21/12 – 28/12 | Pending |

## Shared Contracts & Extension Trace

<!-- Red-Team Fix #4, #5, #6: Canonical schemas reconciled across all 6 phases -->
- **Data Contract (`data/processed/`):** `X_std_full.npy`, `X_pca.npy`, `X_bi_minmax.npy`, `X_echo_std.npy`, `X_echo_minmax.npy`, `feature_names_bi.json`, `tracks_meta.parquet` (`row_idx`, `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo`, `genre_top`, `is_labeled`, `split`), `query_indices.json` (`val_queries` = 886 FMA native val labeled tracks, `test_queries` = 849 FMA native test labeled tracks), and `data_manifest.json` (SHA-256 digests of raw CSVs & processed artifacts + `SEED = 42`).
- **Model Interface (`src/models/base.py`):** `fit(X: np.ndarray) -> self`, `get_labels() -> np.ndarray | None`, and `recommend(query_indices: np.ndarray, k: int = 10, exclude_same_artist: bool = False) -> dict[int, list[int]]`.
- **Locked Config Schema (`results/best_{clustering,biclustering}.json`):**
  ```json
  { "<model_key>": { "feature_set": "pca|std_full|bi_minmax", "params": {}, "val_genre_p10": 0.0, "val_query_ms": 0.0 } }
  ```
- **Extension Trace:** Credible next variant = swapping FMA for **Spotify Tracks 114K** (`dataset.csv`) or adding **SOM / DBSCAN-on-PCA**. Only `src/data_prep.py` or one class in `src/models/` changes; `src/evaluate.py`, `src/models/base.py`, and Phase 5–6 scripts remain untouched.

## Success Criteria

- [ ] **Test Pass 1 (18/12):** `pytest tests/test_data_prep.py tests/test_evaluate.py tests/test_baseline.py` passes 100%; `data/processed/` verified with 0 NaNs/Infs, 0 zero-variance cols, artist-disjoint native FMA splits, and SHA-256 manifest.
- [ ] **Test Pass 2 (22/12):** All 6 clustering/bi-clustering models produce finite Internal, External, and RecSys metrics (and Cosine KNN baseline produces finite RecSys metrics on all 3 feature spaces), locking Pareto-valid `best_*.json` configs from `val_queries` only.
- [ ] **Test Pass 3 (26/12):** Clean Colab Pro "Restart & Run All" passes end-to-end across all 4 notebooks with 0 errors; all numbers in `report/final_report.md` and slides match `results/test_metrics_overall.csv`.
- [ ] **Code Freeze (27/12) & Submission (28/12):** Final deliverables packaged and ready for defense.

## Red Team Review

### Session — 2026-12-16
**Findings:** 9 deduplicated (9 accepted, 0 rejected)
**Severity breakdown:** 5 Critical, 3 High, 1 Medium

| # | Finding | Severity | Disposition | Applied To |
|---|---|---|---|---|
| 1 | Clipping order creates 23 new zero-variance cols (`chroma_*/max`) | Critical | Accept | Phase 1 |
| 2 | Same-artist/same-album leakage (89% shared artist) — use FMA native `('set', 'split')` + `same_artist_rate@10` | Critical | Accept | Phase 1, Phase 2 |
| 3 | 3,774 unlabeled tracks (28.7%) `0/0` NaN bug & `Experimental` ($n=17$) macro instability | Critical | Accept | Phase 1, Phase 2, Phase 5 |
| 4 | EchoNest-8 ablation (`X_echo_std.npy`) crashes `NMF` & corrupts Spectral Bi-clustering | Critical | Accept | Phase 1, Phase 4, Phase 5 |
| 5 | Cross-space Internal metric comparison & missing baseline feature-space parity | Critical | Accept | Phase 2, Phase 3, Phase 4, Phase 5 |
| 6 | Cross-phase schema mismatches (`tracks_meta.parquet`, `get_labels`, Phase 4 export attrs, CSV `n_clusters`, `README.md`) | High | Accept | Plan, Phases 1–5, README |
| 7 | Archive allowlist (skip `not_found.pickle`), `os.path.commonpath`, CSV SHA-256, & Colab acquisition contract | High | Accept | Phase 1, Phase 6 |
| 8 | Raw-mean subspace weighting (`mu_r`) dominated by globally high features + empty row-cluster guard | High | Accept | Phase 4 |
| 9 | Pareto-constrained $k$-selection & parallel report drafting (21–24/12) to prevent 25/12 bottleneck | Medium | Accept | Plan, Phases 3–4, Phase 6 |

### Whole-Plan Consistency Sweep
- Files reread: `plan.md`, `phase-01-start.md`, `phase-02-eval-harness-and-baseline.md`, `phase-03-one-way-clustering.md`, `phase-04-biclustering.md`, `phase-05-unified-ablations-and-case-studies.md`, `phase-06-report-slides-and-qa-freeze.md`, `README.md`
- Decision deltas checked: 9
- Reconciled stale references: 9 (`StratifiedShuffleSplit` → native FMA `('set', 'split')`, `tracks_meta.parquet` schema, `X_echo_minmax.npy`, shared `X_eval = X_pca.npy`, `get_labels() -> np.ndarray | None`, CSV `k` → `n_clusters`/`n_col_clusters`, `04_final_comparison_and_cases.ipynb`)
- Unresolved contradictions: 0

## Validation Log

### Session 1 — 2026-12-16
**Trigger:** Post-red-team verification gate (`--hard` mode)
- **Tier:** Full (6 phases; live dataset facts verified directly against `data/raw/fma_metadata/`).
- **Claims checked:** 9 (dataset intersection, zero-var post-clip, unlabeled count, artist/album sharing, native FMA split counts, archive SHA-1).
- **Verified:** 9 | **Failed:** 0 | **Unverified:** 0.

<!-- slug: fma-music-rec-clustering-biclustering -->
