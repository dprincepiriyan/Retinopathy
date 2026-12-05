"""Prepare the DDR dataset (Kaggle "DDR dataset", `DDR.zip`) as extra Stage-2 grading data.

DDR: 147 Chinese hospitals, ICDR grades 0-4 (the Kaggle copy already drops DDR's
"ungradable" class 5). It adds ~3x the mild, ~4.5x the PDR and ~2.4x the severe
examples of APTOS, from cameras APTOS never saw.

Same writer, pHash dedup and fold scheme as `airogs_manifest.py`. This Kaggle copy has
no official split and no patient IDs, so a stratified 15% per grade becomes a locked DDR
test split (fold 0); the APTOS test split stays the v1-vs-v2 comparison.

Usage:
    python -m src.data.ddr_manifest --zip datasets/DDR.zip --data-root data/processed
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import zipfile
from pathlib import Path
from typing import Dict

from src.data.airogs_manifest import process_dedup_and_write

DDR_SOURCE = "ddr"
DDR_MANIFEST_NAME = "ddr_grading_splits.csv"
DDR_IMAGE_DIR = "ddr_512"
TEST_FRACTION = 0.15


def build_ddr_manifest(zip_path: str | Path, data_root: str | Path, workers: int = 0, seed: int = 42) -> Dict:
    zip_path, data_root = Path(zip_path), Path(data_root)
    with zipfile.ZipFile(zip_path) as zf:
        member_of = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
        labels = list(csv.DictReader(io.TextIOWrapper(zf.open("DR_grading.csv"), encoding="utf-8")))

    items, by_grade = [], {}
    for r in sorted(labels, key=lambda r: r["id_code"]):
        image_id = f"ddr_{Path(r['id_code']).stem}"
        grade = int(r["diagnosis"])
        if r["id_code"] not in member_of or not 0 <= grade <= 4:
            continue
        by_grade.setdefault(grade, []).append(image_id)
        items.append({
            "member_name": member_of[r["id_code"]],
            "image_id": image_id,
            "patient_id": image_id,  # no patient IDs in this copy
            "laterality": "OD",      # unknown; same default as APTOS
            "dr_grade": grade,
            "glaucoma": 0,
            "cataract": 0,
            "source_dataset": DDR_SOURCE,
            "stage_role": "stage2_grading_ddr",
        })

    rng = random.Random(seed)
    test_ids = set()
    for grade in sorted(by_grade):
        ids = by_grade[grade][:]
        rng.shuffle(ids)
        test_ids.update(ids[: round(TEST_FRACTION * len(ids))])
    return process_dedup_and_write(
        items, zip_path, data_root, DDR_IMAGE_DIR, DDR_MANIFEST_NAME,
        {i["image_id"]: i["image_id"] in test_ids for i in items}, "dr_grade", save_768=True, workers=workers,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--data-root", default="data/processed")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    print(build_ddr_manifest(args.zip, args.data_root, args.workers))


if __name__ == "__main__":
    main()
