"""Prepare EyePACS-AIROGS-light-V2 (Kaggle `glaucoma.zip`) as extra Stage-1 glaucoma data.

Why: Stage-1 glaucoma labels otherwise exist only for ODIR, so P(glaucoma) is unreliable on
other cameras (83% of APTOS test scans were flagged). AIROGS adds RG/NRG labels from EyePACS
screening sites, including eyes with DR, so neither camera nor DR lesions predict glaucoma.

Images go through the exact training-data writer (FOV crop, IQA gate, green/LAB CLAHE,
INTER_AREA 512 px, JPEG q96). Near-duplicates of any scan already in the Stage-1/Stage-2
manifests are dropped (pHash, <= 2 bits), so no AIROGS image can leak an existing test scan.

Limits: the light-V2 release has no patient IDs, so both eyes of one person can land in
different splits; treat the AIROGS test AUC as slightly optimistic and judge the fix by the
ODIR AUC and the APTOS flag rate instead.

Usage:
    python -m src.data.airogs_manifest --zip datasets/glaucoma.zip --data-root data/processed
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

from src.data.dataset_cleaner_cli import _process_zip_batch_worker
from src.data.datasets import deduplicate_records_by_phash
from src.data.stage1_manifest import AIROGS_MANIFEST_NAME

AIROGS_SOURCE = "airogs_light_v2"
AIROGS_IMAGE_DIR = "airogs_512"
COLUMNS = ["image_id", "patient_id", "laterality", "stage_role", "dr_grade", "glaucoma", "cataract",
           "source_dataset", "fold", "split", "quality_score", "phash", "path_512", "path_768"]


def assign_splits(rows: List[Dict], seed: int = 42) -> None:
    """Kaggle `test` -> locked test (fold 0); train + validation -> folds 1-4, stratified by label."""
    rng = random.Random(seed)
    for label in ("0", "1"):
        pool = [r for r in rows if r["kaggle_folder"] != "test" and str(r["glaucoma"]) == label]
        rng.shuffle(pool)
        for i, r in enumerate(pool):
            r["split"], r["fold"] = "train_val", 1 + i % 4
    for r in rows:
        if r["kaggle_folder"] == "test":
            r["split"], r["fold"] = "test", 0


def build_airogs_manifest(zip_path: str | Path, data_root: str | Path, workers: int = 0) -> Dict[str, int]:
    import zipfile

    zip_path, data_root = Path(zip_path), Path(data_root)
    out_dir = data_root / AIROGS_IMAGE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        meta_name = next(n for n in zf.namelist() if n.endswith("metadata.csv"))
        meta = list(csv.DictReader(io.TextIOWrapper(zf.open(meta_name), encoding="utf-8")))
    root = meta_name.rsplit("/", 1)[0]
    items, folder_of = [], {}
    for m in meta:
        image_id = f"airogs_{Path(m['file_name']).stem}"
        folder_of[image_id] = m["folder"]
        items.append({
            "member_name": f"{root}/{m['folder']}/{m['label']}/{m['file_name']}",
            "image_id": image_id,
            "patient_id": image_id,  # light-V2 ships no patient IDs
            "laterality": "OD",      # unknown; same default as APTOS
            "dr_grade": 0,           # masked in the Stage-1 manifest (unknown)
            "glaucoma": int(m["label_binary"]),
            "cataract": 0,           # masked (unknown)
            "source_dataset": AIROGS_SOURCE,
            "stage_role": "stage1_triage_airogs",
        })

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    k = max(1, len(items) // (workers * 4))
    tasks = [(str(zip_path), items[i:i + k], str(out_dir), "", False) for i in range(0, len(items), k)]
    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(_process_zip_batch_worker, tasks):
            results.extend(batch)
    kept = [r for r in results if r["status"] == "GRADABLE_KEPT"]

    # Existing scans go first, so an AIROGS image matching any of them is the one dropped.
    existing = []
    for name in ("stage1_triage_splits.csv", "stage2_grading_splits.csv"):
        with open(data_root / name, encoding="utf-8") as f:
            existing += [{"phash": r["phash"], "image_id": r["image_id"]} for r in csv.DictReader(f)]
    unique, _ = deduplicate_records_by_phash(existing + kept, max_hamming_distance=2)
    unique_ids = {r["image_id"] for r in unique}
    rows = [r for r in kept if r["image_id"] in unique_ids]
    for r in rows:
        r["kaggle_folder"] = folder_of[r["image_id"]]
    assign_splits(rows)

    with open(data_root / AIROGS_MANIFEST_NAME, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["image_id"]))
    return {
        "metadata_rows": len(meta),
        "rejected_iqa": sum(r["status"] == "REJECTED_IQA" for r in results),
        "unreadable": sum(r["status"] == "CORRUPT_UNREADABLE" for r in results),
        "duplicates_dropped": len(kept) - len(rows),
        "kept": len(rows),
        "kept_glaucoma": sum(int(r["glaucoma"]) for r in rows),
        "test": sum(r["split"] == "test" for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--data-root", default="data/processed")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    print(build_airogs_manifest(args.zip, args.data_root, args.workers))


if __name__ == "__main__":
    main()
