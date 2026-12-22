---
title: "EDA and manifest validation"
date: 2026-12-22
summary: "The notebook now plots raw values and reports both dataset sizes. Tests require all eight hashes."
---

## What happened
The EDA used scaled instrumentalness and only printed the final track count. A temporary manifest missing the X_pca.npy hash passed the original test.

## Decision
Join raw EchoNest values by track ID to preserve the 11-column metadata schema. Count unique IDs in tracks.csv and check the full set of checksum keys before comparing digests.

## Validation and next steps
All 16 tests passed and the incomplete manifest was rejected. Local notebook execution confirmed 106,574 source tracks, 13,129 processed tracks and 9,355 matching raw values. Fresh Colab verification and team handoff remain open.