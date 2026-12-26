"""Check the published Phase 5 bundle without refitting or reading test labels."""
import hashlib
import json
from pathlib import Path

from src.config import RESULTS_DIR, compute_file_hash

CONFIG_FILES = ("best_clustering.json", "best_biclustering.json")
INPUT_FILES = (*CONFIG_FILES, "val_clustering.csv", "val_biclustering.csv")
OUTPUT_FILES = {
    "test_metrics_overall.csv", "test_metrics_by_genre.csv", "ablation_features.csv",
    "case_studies.csv", "bicluster_profiles.csv", "bicluster_export.npz",
}
LOCK_FILE = "final_eval_manifest.json"


def digest(path):
    """Git may convert LF to CRLF. Normalize only checked-in text files."""
    if path.suffix in {".csv", ".json"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return compute_file_hash(path)


def verify_results(results=RESULTS_DIR):
    results = Path(results)
    saved = json.loads((results / LOCK_FILE).read_text(encoding="utf-8"))
    for group, expected in [("inputs", set(INPUT_FILES)), ("outputs", OUTPUT_FILES)]:
        if set(saved[group]) != expected:
            raise ValueError(f"Incomplete Phase 5 {group}")
        for filename, signature in saved[group].items():
            if digest(results / filename) != signature:
                raise ValueError(f"Changed Phase 5 file: {filename}")
    return saved
