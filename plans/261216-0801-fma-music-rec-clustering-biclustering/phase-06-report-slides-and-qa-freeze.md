---
phase: 6
title: "Phase 6: Report, Slides, Test Pass 3 & Submission Freeze"
status: todo
priority: P1
effort: 7d
dependencies: [5]
owner: "Member 6 (+ All)"
deadline: "2026-12-28"
---

# Phase 6: Report, Slides, Test Pass 3 & Submission Freeze

<!-- Red-Team Fix #9: Member 6 drafts static report/slide sections on 21/12-24/12 in parallel with Phases 3-5, leaving 25/12 evening strictly for plugging in final numbers & figures -->

## Goal

Draft static report/slide sections in parallel (21/12–24/12), integrate final results (25/12), execute **Test Pass 3 (26/12 — Full Colab Pro "Restart & Run All" QA & Defense Dry-Run)**, enforce **Code Freeze (27/12)**, and submit on **28/12**.

## Files to Create / Modify

- Create: `report/final_report.md` (complete ML2 report: Problem & Locked Scope, Related Work, FMA Dataset & EchoNest 2016 History, Data Mining Pipeline [DM2 Cleaning/Scaling → DM2.5/DM3 PCA/Feature Selection], 1-Way Clustering vs. Bi-clustering Methodology, 3-Layer Evaluation Results [noting global `X_pca` Internal evaluation caveat + artist-excluded P@10], Feature Ablation & Imbalanced-Genre Error Analysis, Qualitative Top-10 & Bicluster Case Studies, Limitations & Conclusion)
- Create: `report/presentation_outline.md` (12–15 slide deck script mapping each slide to `results/figures/fig1`–`fig5` + speaker assignments for all 6 members)

## Requirements

- [ ] **Parallel Drafting (21/12 – 24/12):** Member 6 completes Problem Formulation, Related Work, FMA/EchoNest History, DM2–DM3 Pipeline, and Methodology sections + slide template before Phase 5 finishes on 25/12.
- [ ] **Report Alignment with ML2 Lectures:** Explicitly reference *DM 2* (cleaning, normalization, Cosine similarity), *DM 2.5 & DM 3* (correlation filter, PCA 90% variance), and *DM3 Clustering* (K-Means, AHC, Davies-Bouldin, Intra-class variance, Purity, Rand Index, Jaccard), plus explain why DBSCAN underperforms on high-dimensional audio spaces.
- [ ] **Test Pass 3 (26/12 — Full Reproducibility QA):**
  1. Verify `colab_bootstrap()` downloads/extracts allowlisted FMA CSVs cleanly on a fresh Colab Pro runtime (no manual file uploads).
  2. Run `pytest -v` (100% pass).
  3. Run "Restart & Run All" on `01_eda_fma.ipynb`, `02_one_way_clustering.ipynb`, `03_biclustering.ipynb`, and `04_final_comparison_and_cases.ipynb` with 0 errors.
  4. Cross-check every number in `report/final_report.md` and slides against `results/test_metrics_overall.csv` (0 discrepancies).
  5. Verify `.gitignore` blocks raw data/secrets and no credentials exist in committed notebooks.
- [ ] **Defense Dry-Run (26/12 Evening):** 15-minute timed team run-through + Q&A prep ("Why 13K EchoNest vs 106K tracks?", "How many labels?", "How do you prevent same-album recommendation shortcuts?", "Why Bi-clustering over 1-Way Clustering?").
- [ ] **Code Freeze (27/12):** Only bug/typo fixes from Test Pass 3; tag release `v1.0-submission`.
- [ ] **Submission (28/12):** Export PDF report, slides, and clean repository/Colab links.

## Todo

- [ ] Draft static sections of `report/final_report.md` and slide skeleton (21/12 – 24/12)
- [ ] Plug in verified Phase 5 CSV tables and `fig1`–`fig5` (25/12 Evening)
- [ ] Execute **Test Pass 3 (26/12)**: fresh Colab Pro `colab_bootstrap()` + `pytest -v` + "Restart & Run All" + number audit
- [ ] Conduct 6-member Defense Dry-Run (26/12 Evening)
- [ ] Fix any QA issues & enforce **Code Freeze (27/12)**
- [ ] Final **Submission (28/12)**

## Verification (Test Pass 3 — 26/12)

```bash
pytest -v
python -m src.data_prep --seed 42
python -m src.run_final_eval
```

## Success Criteria

- 100% `pytest` pass and clean fresh-runtime Colab Pro "Restart & Run All" across all 4 notebooks on **26/12**.
- Zero numeric discrepancies between `results/*.csv` and `report/final_report.md` / slides by **27/12 Code Freeze**.
- Complete package submitted on **28/12**.
