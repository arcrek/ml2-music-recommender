---
title: "Colab bootstrap and processed cache verification"
date: 2026-12-22
summary: "The EDA notebook now loads project code on Colab and rebuilds corrupt processed data."
---

## What happened
An isolated import failed because src was absent. The notebook trusted any existing manifest.

## Decision
Use the local checkout when available. Otherwise on Colab clone preprocessing revision 07414f5. Validate the seed and eight file digests before use and after any rebuild.

## Validation and next steps
All 17 tests passed. A local Colab simulation cloned the repository and rebuilt a damaged PCA file using existing raw CSVs after a full CSV copy exceeded free disk space. Both plots were exported. Hosted Colab and fresh dataset download remain unverified.