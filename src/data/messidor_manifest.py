"""Prepare Messidor-2 as an external, test-only Stage-2 set (a French hospital camera the model never saw).

Images: Kaggle `xyaustin/messidor2` (original PNG/JPG). Grades: Kaggle `google-brain/messidor2-dr-grades`
(`messidor_data.csv`, retina-specialist adjudicated ICDR 0-4). Ungradable images have no grade and are skipped.

Same writer and pHash dedup as `ddr_manifest.py`; every kept row is test (fold 0). Never add this manifest to
`data.extra_manifests`, or the external test stops being external.

Usage:
    python -m src.data.messidor_manifest --zip datasets/messidor2.zip --grades datasets/messidor_data.csv
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path
from typing import Dict

from src.data.airogs_manifest import process_dedup_and_write

MESSIDOR_SOURCE = "messidor2"
MESSIDOR_MANIFEST_NAME = "messidor2_test_splits.csv"
MESSIDOR_IMAGE_DIR = "messidor2_512"


def build_messidor_manifest(zip_path: str | Path, grades_csv: str | Path, data_root: str | Path, workers: int = 0) -> Dict:
    zip_path, data_root = Path(zip_path), Path(data_root)
    with zipfile.ZipFile(zip_path) as zf:
        member_of = {n.rsplit("/", 1)[-1].lower(): n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))}
    with open(grades_csv, encoding="utf-8") as f:
        grades = list(csv.DictReader(f))

    items = []
    for r in grades:
        name, grade = r["image_id"].strip(), (r.get("adjudicated_dr_grade") or "").strip()
        if not grade or name.lower() not in member_of:  # ungradable, or image missing from this copy
            continue
        image_id = f"messidor2_{Path(name).stem}"
        items.append({
            "member_name": member_of[name.lower()],
            "image_id": image_id,
            "patient_id": image_id,  # pairs of eyes share no ID in this release; test-only, so no leakage risk
            "laterality": "OD",
            "dr_grade": int(float(grade)),
            "glaucoma": 0,
            "cataract": 0,
            "source_dataset": MESSIDOR_SOURCE,
            "stage_role": "stage2_external_test",
        })
    return process_dedup_and_write(
        items, zip_path, data_root, MESSIDOR_IMAGE_DIR, MESSIDOR_MANIFEST_NAME,
        {i["image_id"]: True for i in items}, "dr_grade", workers=workers,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--data-root", default="data/processed")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    print(build_messidor_manifest(args.zip, args.grades, args.data_root, args.workers))


if __name__ == "__main__":
    main()
