"""Score the deployed Stage-2 fold ensemble on an external test-only manifest (e.g. Messidor-2).

Same fold-averaging as `aggregate_cv` and the same calibrated report as `calibration_params.json`'s
`test_report`, so the numbers compare like-for-like with the APTOS/DDR test results.

Usage (GPU recommended):
    python -m src.training.external_eval --manifest data/processed/messidor2_test_splits.csv --out messidor2_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.datasets import PreprocessedManifestDataset
from src.models.factory import load_model_checkpoint
from src.training.calibration import evaluate_calibrated
from src.training.common import make_loader
from src.training.stage2 import predict_stage2
from src.utils.tpu_accelerator import ColabTPUAccelerator


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ckpt, out = Path(args.checkpoints), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    accel = ColabTPUAccelerator(prefer_tpu=False)

    parts = []
    for path in sorted(ckpt.glob("stage2_grader_fold*.pth")):
        model, spec, _ = load_model_checkpoint(path, device=accel.device)
        ds = PreprocessedManifestDataset(manifest_csv=args.manifest, split="test", resolution=int(spec["input_size"]),
                                         data_root_override=str(Path(args.manifest).parent))
        parts.append(predict_stage2(model, make_loader(ds, 32, False, 2, accel.device.type == "cuda", 42), accel))
        print(f"{path.name}: {len(ds)} images")
    if not parts:
        raise FileNotFoundError(f"no stage2_grader_fold*.pth in {ckpt}")
    ens = {
        "probs": np.mean([p["probs"] for p in parts], axis=0),
        "continuous_scores": np.mean([p["continuous_scores"] for p in parts], axis=0),
        "referable_probs": np.mean([p["referable_probs"] for p in parts], axis=0),
        "member_referable_std": np.std([p["referable_probs"] for p in parts], axis=0),
        "targets": parts[0]["targets"],
        "image_ids": parts[0]["image_ids"],
    }
    np.savez_compressed(out / "external_ensemble.npz", **ens)

    cal = json.loads((ckpt / "calibration_params.json").read_text())
    report = evaluate_calibrated(ens, np.array(cal["qwk_thresholds"]), cal["temperature"],
                                 cal["conformal_q_hat"], cal["conformal_alpha"])
    (out / "external_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
