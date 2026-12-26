"""Project configuration and safe FMA metadata archive bootstrap utilities."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

SEED: int = 42
FMA_ZIP_URL: str = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
FMA_ZIP_SHA1: str = "f0df49ffe5f2a6008d7dc83c6915b31835dfe733"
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


def compute_file_hash(
    path: Path,
    algorithm: str = "sha256",
    chunk_size: int = 1024 * 1024,
) -> str:
    """Compute a streaming hex digest for a file without loading it into RAM."""
    hasher = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_zip_sha1(zip_path: Path, expected_sha1: str = FMA_ZIP_SHA1) -> str:
    """Verify the SHA-1 digest of an FMA metadata archive."""
    actual = compute_file_hash(Path(zip_path), algorithm="sha1")
    if actual != expected_sha1.lower():
        raise ValueError(
            f"SHA-1 mismatch for {zip_path}: expected {expected_sha1}, got {actual}"
        )
    return actual


def get_raw_csv_paths(raw_dir: Path = DATA_RAW_DIR) -> dict[str, Path]:
    """Return canonical paths to the four allowlisted FMA metadata CSV files."""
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
    verify_sha1: bool = True,
) -> dict[str, str]:
    """Safely extract only allowlisted FMA CSV files with Zip-Slip protection."""
    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_file}")

    if verify_sha1:
        verify_zip_sha1(zip_file)

    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    dest_root = os.path.abspath(dest_path)

    extracted_hashes: dict[str, str] = {}
    with zipfile.ZipFile(zip_file, "r") as zf:
        members = zf.namelist()
        for member in members:
            target_abs = os.path.abspath(os.path.join(dest_root, member))
            if os.path.commonpath([dest_root, target_abs]) != dest_root:
                raise ValueError(f"Unsafe zip member path detected: {member}")

        member_set = set(members)
        missing = [m for m in allowlist if m not in member_set]
        if missing:
            raise FileNotFoundError(
                f"Archive {zip_file} is missing allowlisted members: {missing}"
            )

        for member in allowlist:
            target_path = Path(os.path.abspath(os.path.join(dest_root, member)))
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted_hashes[target_path.name] = compute_file_hash(
                target_path, algorithm="sha256"
            )

    return extracted_hashes


def download_fma_zip(
    dest_zip: Path,
    url: str = FMA_ZIP_URL,
    expected_sha1: str = FMA_ZIP_SHA1,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download fma_metadata.zip atomically and verify its SHA-1 checksum."""
    dest_path = Path(dest_zip)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    report_step = 50 * 1024 * 1024

    try:
        downloaded = 0
        next_report = report_step
        with urllib.request.urlopen(url, timeout=120) as response, part_path.open(
            "wb"
        ) as out_file:
            while chunk := response.read(chunk_size):
                out_file.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    print(f"Downloaded {downloaded // (1024 * 1024)} MB...")
                    next_report += report_step

        verify_zip_sha1(part_path, expected_sha1=expected_sha1)
        part_path.replace(dest_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    return dest_path


def colab_bootstrap(
    zip_path: Path | None = None,
    raw_dir: Path = DATA_RAW_DIR,
    force_download: bool = False,
) -> Path:
    """Ensure directories and allowlisted FMA CSVs exist for Colab or local runs."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    csv_paths = get_raw_csv_paths(raw_path)
    if (
        not force_download
        and all(p.is_file() and p.stat().st_size > 0 for p in csv_paths.values())
    ):
        return raw_path / "fma_metadata"

    if zip_path is not None:
        resolved_zip = Path(zip_path)
        if not resolved_zip.is_file():
            raise FileNotFoundError(f"Provided FMA zip not found: {resolved_zip}")
    else:
        resolved_zip = raw_path / "fma_metadata.zip"
        if force_download or not resolved_zip.is_file():
            download_fma_zip(resolved_zip)

    extract_fma_zip(resolved_zip, dest_dir=raw_path, verify_sha1=True)
    return raw_path / "fma_metadata"
