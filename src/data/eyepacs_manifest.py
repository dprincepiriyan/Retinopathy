"""Prepare a class-balanced EyePACS subset (Kaggle `tanlikesmath/diabetic-retinopathy-resized`) for Stage-2.

Why: on Messidor-2 (unseen hospital) referable sensitivity drops from 94% to 81.5%; EyePACS adds many US
clinics and cameras. All grade 3/4 images are used and the common grades are capped, because full EyePACS is
73% grade 0 and its single-grader labels are noisy. Train/val only: no EyePACS test split.

Same writer and pHash dedup as `ddr_manifest.py` (also against the DDR and Messidor-2 images). Both eyes of a
patient stay in one fold.

Usage:
    python -m src.data.eyepacs_manifest --zip diabetic-retinopathy-resized.zip --data-root data/processed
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

EYEPACS_SOURCE = "eyepacs"
EYEPACS_MANIFEST_NAME = "eyepacs_grading_splits.csv"
EYEPACS_IMAGE_DIR = "eyepacs_512"
MAX_PER_GRADE = {0: 2000, 1: 2000, 2: 2400}  # grades 3 and 4: all


def build_eyepacs_manifest(zip_path: str | Path, data_root: str | Path, workers: int = 0, seed: int = 42) -> Dict:
    zip_path, data_root = Path(zip_path), Path(data_root)
    with zipfile.ZipFile(zip_path) as zf:
        member_of = {Path(n).stem: n for n in zf.namelist() if n.startswith("resized_train/") and n.endswith(".jpeg")}
        labels = list(csv.DictReader(io.TextIOWrapper(zf.open("trainLabels.csv"), encoding="utf-8")))

    by_grade: Dict[int, list] = {}
    for r in sorted(labels, key=lambda r: r["image"]):
        if r["image"] in member_of:
            by_grade.setdefault(int(r["level"]), []).append(r["image"])

    rng = random.Random(seed)
    items = []
    for grade, names in sorted(by_grade.items()):
        rng.shuffle(names)
        for name in names[: MAX_PER_GRADE.get(grade)]:
            patient, side = name.split("_")  # "10_left"
            items.append({
                "member_name": member_of[name],
                "image_id": f"eyepacs_{name}",
                "patient_id": f"eyepacs_{patient}",
                "laterality": {"left": "OS", "right": "OD"}[side],
                "dr_grade": grade,
                "glaucoma": 0,
                "cataract": 0,
                "source_dataset": EYEPACS_SOURCE,
                "stage_role": "stage2_grading_eyepacs",
            })
    return process_dedup_and_write(
        items, zip_path, data_root, EYEPACS_IMAGE_DIR, EYEPACS_MANIFEST_NAME,
        {i["image_id"]: False for i in items}, "dr_grade", workers=workers,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--data-root", default="data/processed")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    print(build_eyepacs_manifest(args.zip, args.data_root, args.workers))


if __name__ == "__main__":
    main()
