"""Project paths, seed, and FMA metadata archive bootstrap utilities."""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

SEED: int = 42
FMA_ZIP_URL: str = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
ALLOWLISTED_CSV_MEMBERS: tuple[str, ...] = (
    "fma_metadata/tracks.csv",
    "fma_metadata/genres.csv",
    "fma_metadata/echonest.csv",
    "fma_metadata/features.csv",
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


def get_raw_csv_paths(raw_dir: Path = DATA_RAW_DIR) -> dict[str, Path]:
    """Return paths to the four FMA metadata CSV tables."""
    base_dir = Path(raw_dir) / "fma_metadata"
    return {
        "tracks.csv": base_dir / "tracks.csv",
        "genres.csv": base_dir / "genres.csv",
        "echonest.csv": base_dir / "echonest.csv",
        "features.csv": base_dir / "features.csv",
    }


def extract_fma_zip(
    zip_path: Path,
    dest_dir: Path = DATA_RAW_DIR,
    allowlist: tuple[str, ...] = ALLOWLISTED_CSV_MEMBERS,
) -> Path:
    """Extract allowlisted FMA CSV files safely with Zip-Slip path checking."""
    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_file}")

    dest_root = os.path.abspath(dest_dir)
    os.makedirs(dest_root, exist_ok=True)

    with zipfile.ZipFile(zip_file, "r") as zf:
        members = zf.namelist()
        for member in members:
            target_abs = os.path.abspath(os.path.join(dest_root, member))
            if os.path.commonpath([dest_root, target_abs]) != dest_root:
                raise ValueError(f"Unsafe zip member path detected: {member}")

        missing = [m for m in allowlist if m not in set(members)]
        if missing:
            raise FileNotFoundError(f"Archive missing required CSVs: {missing}")

        for member in allowlist:
            target_path = Path(os.path.join(dest_root, member))
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)

    return Path(dest_root) / "fma_metadata"


def ensure_raw_data(
    raw_dir: Path = DATA_RAW_DIR,
    zip_path: Path | None = None,
) -> Path:
    """Ensure raw FMA CSVs exist locally (downloading fma_metadata.zip if needed)."""
    raw_path = Path(raw_dir)
    for folder in (raw_path, DATA_PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    csv_paths = get_raw_csv_paths(raw_path)
    if all(p.is_file() and p.stat().st_size > 0 for p in csv_paths.values()):
        return raw_path / "fma_metadata"

    resolved_zip = Path(zip_path) if zip_path is not None else raw_path / "fma_metadata.zip"
    if not resolved_zip.is_file():
        print(f"Downloading {FMA_ZIP_URL} -> {resolved_zip} ...")
        urllib.request.urlretrieve(FMA_ZIP_URL, resolved_zip)

    return extract_fma_zip(resolved_zip, dest_dir=raw_path)
