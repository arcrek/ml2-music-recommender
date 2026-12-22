---
title: Plan member1-data-prep-pca (--fast)
date: 2026-12-22
summary: "Created 3-phase Member 1 execution plan (environment/bootstrap, FMA cleaning/PCA pipeline, Test Pass 1 + EDA + team handoff) for ml2-music-recommender."
---

# Plan member1-data-prep-pca (--fast)

Created a dedicated 3-phase execution plan under `plans/261222-2003-member1-data-prep-pca/` translating Phase 1 of the validated master plan (`plans/261216-0801-fma-music-rec-clustering-biclustering/phase-01-start.md`) into concrete tasks, guardrails, and verification commands for Member 1 (`Data & Preprocessing Lead`).

## Key Decisions

- **3-Phase Breakdown:** Separated Environment/Bootstrap (`src/config.py`, `requirements.txt`), Data Pipeline (`src/data_prep.py` producing all 9 `data/processed/` artifacts), and Verification/Handoff (`tests/test_data_prep.py`, `notebooks/01_eda_fma.ipynb`, branch/PR handoff).
- **Correlation Pruning Priority Order:** Explicitly ordered features `[8 EchoNest] + [librosa mean/std] + [remaining librosa stats]` before `|r| > 0.95` pruning so EchoNest (`tempo`, `instrumentalness`) and interpretable `mean`/`std` features are never dropped in favor of redundant stats.
- **Float32 `[0.0, 1.0]` Clamping Guard:** Clamped `X_bi_minmax` and `X_echo_minmax` to `[0.0, 1.0]` after `MinMaxScaler` and `.astype(np.float32)` so floating-point precision drift cannot trigger Member 4's strict `ValueError` non-negativity check.
- **Explicit Manifest Schema:** Standardized `data_manifest.json` keys (`raw_csv_sha256`, `artifacts_sha256`, shapes, PCA metrics, dropped column lists) to align cleanly with Member 2's `verify_data_manifest()`.

## Follow-Ups

- Confirm user's target runtime (local `.venv` vs. Google Colab Pro) and whether `fma_metadata.zip` is already downloaded locally.
- Proceed with `/akk-implement plans/261222-2003-member1-data-prep-pca/plan.md` once user approves.

> Historical work record — not durable authority. Prefer docs/specs/ADRs for current decisions.
