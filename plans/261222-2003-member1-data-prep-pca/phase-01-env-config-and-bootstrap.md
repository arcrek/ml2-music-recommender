---
phase: 1
title: "Phase 1: Environment, Config & Safe FMA Bootstrap"
status: completed
priority: P1
effort: "2h"
dependencies: []
---

# Phase 1: Environment, Config & Safe FMA Bootstrap

## Goal

Establish reproducible Python dependencies, project path/seed configuration, and a Zip-Slip-safe, allowlist-only FMA archive bootstrapper that works identically locally (Python 3.12 `.venv`) and on a fresh Google Colab Pro runtime.

## Files to Create / Verify

- Verify: `.gitignore` (already present — confirm it excludes `data/raw/`, `data/processed/`, `data/csv/`, `*.zip`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.env`)
- Create: `requirements.txt` (pinned compatible versions for Python 3.12 & Colab Pro: `numpy`, `scipy`, `pandas`, `scikit-learn>=1.4`, `matplotlib`, `seaborn`, `pyarrow`, `pytest`)
- Create: `src/__init__.py`
- Create: `src/config.py`:
  - Constants:
    - `SEED = 42`
    - `FMA_ZIP_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"`
    - `FMA_ZIP_SHA1 = "f0df49ffe5f2a6008d7dc83c6915b31835dfe733"`
    - `ALLOWLISTED_CSV_MEMBERS = ("fma_metadata/tracks.csv", "fma_metadata/echonest.csv", "fma_metadata/features.csv")`
  - Paths anchored from `Path(__file__).resolve().parent.parent`:
    - `PROJECT_ROOT`, `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `RESULTS_DIR`, `FIGURES_DIR`
  - Functions (or shared cleanly with `src/data_prep.py` with zero circular imports):
    - `extract_fma_zip(zip_path: Path, dest_dir: Path = DATA_RAW_DIR) -> dict[str, str]`: verifies SHA-1 of `zip_path` against `FMA_ZIP_SHA1`, enforces `os.path.commonpath([dest_abs, target_abs]) == dest_abs` Zip-Slip guard on every member, extracts **ONLY** `ALLOWLISTED_CSV_MEMBERS` (never `not_found.pickle` — Red-Team Fix #7), and returns `{filename: sha256_hex}` for the 3 extracted CSVs (`tracks.csv`, `echonest.csv`, `features.csv`).
    - `colab_bootstrap(zip_path: Path | None = None, force_download: bool = False) -> Path`: idempotent bootstrap helper for fresh Colab Pro runtimes and local setups — creates required directories, skips work if all 3 allowlisted CSVs already exist (unless `force_download=True`), otherwise uses provided `zip_path` or streams download from `FMA_ZIP_URL` to a temporary/raw zip path, verifies SHA-1, and calls `extract_fma_zip()`.

## Load-Bearing Assumptions & Risk Assessment

- **Archive Mirror Availability (`os.unil.cloud.switch.ch`):** `fma_metadata.zip` (~358 MB) could be slow or unreachable during a demo or Colab run.
  - *Signal:* HTTP timeout/connection error or SHA-1 mismatch after download.
  - *Response:* Support `--zip-path` / `zip_path` parameter pointing to a local or Google Drive cached `fma_metadata.zip`, and always validate `FMA_ZIP_SHA1` before extracting.
- **Local Python 3.12 Environment:** Current global Python (`3.12.10`) has no ML packages (`numpy`, `pandas`, `scikit-learn`, `pyarrow`, `pytest` are missing).
  - *Signal:* `ModuleNotFoundError` when importing dependencies outside `.venv`.
  - *Response:* Isolate dependencies in `.venv` locally and install via `requirements.txt`; keep `requirements.txt` compatible with Colab Pro's preinstalled stack.

## Tasks & Steps

1. Inspect `.gitignore` to ensure `data/raw/`, `data/processed/`, `*.zip`, and `.venv/` are ignored.
2. Create `requirements.txt` with compatible lower/upper bounds for Python 3.12 and Colab Pro (`scikit-learn>=1.4`, `pyarrow`, `pytest`, etc.).
3. Create local virtual environment `.venv` and install `requirements.txt` (if running locally).
4. Create `src/__init__.py` and `src/config.py` with locked constants, `Path` definitions, Zip-Slip-safe allowlist `extract_fma_zip()`, and idempotent `colab_bootstrap()`.

## Todo

- [x] Verify `.gitignore` covers all raw/processed/archive/venv paths
- [x] Create `requirements.txt` and install into `.venv` (or verify on Colab Pro)
- [x] Implement `src/__init__.py` and `src/config.py` (`SEED=42`, `extract_fma_zip`, `colab_bootstrap`)
- [x] Run config import verification check

## Verification

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -c "from src.config import SEED, FMA_ZIP_SHA1, ALLOWLISTED_CSV_MEMBERS, DATA_RAW_DIR, DATA_PROCESSED_DIR, colab_bootstrap; assert SEED == 42 and len(ALLOWLISTED_CSV_MEMBERS) == 3; print('CONFIG OK')"
```
