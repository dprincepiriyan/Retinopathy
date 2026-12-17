# RetinaNet-Pro: Automated Retinal Disease Screening & DR Severity Classification

An end-to-end, multi-stage deep learning framework for automated retinal pathology screening and fine-grained Diabetic Retinopathy (DR) severity classification.

Designed as an advanced evolution of the multi-stage hybrid paradigm, overcoming early-stage micro-lesion degradation, severe class imbalance, and cross-device domain shifts across multi-centre fundus imaging.

## 🎬 Demo

![RetinaNet-Pro dashboard: two fundus photos are uploaded, the right eye is graded proliferative DR with urgent referral, the left eye is low-risk, and Grad-CAM++ heatmaps show where the model looked](docs/demo.gif)

*Right eye: IDRiD_005 (reference grade 4). Left eye: IDRiD_140 (reference grade 0). The two images come from different patients and were paired only for this demo. The images were never used in training. This is a research prototype, not a medical device.*

> **Image credit:** Fundus photographs from the Indian Diabetic Retinopathy Image Dataset (IDRiD): P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe and F. Meriaudeau, IEEE Dataport, 2018, [doi:10.21227/H25W98](https://dx.doi.org/10.21227/H25W98). They are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the images are shown inside the dashboard, resized and contrast-enhanced, with Grad-CAM++ overlays.

## 📊 Results

Stage-2 DR grading: 4-model ensemble with the deployed calibration and grade thresholds, on images never used for training.

| Test set | Images | Referable DR sensitivity | Referable DR specificity | Referable AUC | QWK (95% CI) | Exact-grade accuracy |
|---|---|---|---|---|---|---|
| APTOS 2019 (held-out split) | 679 | 94.2% | 94.1% | 0.987 | 0.925 (0.907–0.941) | 83.7% |
| DDR (held-out split) | 1,792 | 84.4% | 95.6% | 0.971 | 0.892 (0.878–0.906) | 78.4% |
| **Messidor-2 (external, no training data from this source)** | 1,735 | **81.5%** | **91.0%** | **0.933** | **0.679 (0.648–0.707)** | **59.8%** |

Referable DR means grade 2 or higher. **Messidor-2 is the fairest guide to a new hospital:** performance drops there, mostly because healthy eyes are graded mild and severe or proliferative eyes are graded too low. About 25–28% of eyes are sent to human review instead of getting an automatic grade.

Stage-1 triage on held-out test splits: cataract AUC 0.957, glaucoma AUC 0.935 (ODIR). At the report threshold it catches 80% (AIROGS) and 77% (ODIR) of glaucoma cases.

---

## 🏛️ System Architecture Overview

The system operates across a **6-Tier Modular Pipeline (Tiers 0–5)**:

1. **Tier 0: Deterministic Clinical Preprocessing & Quality Gate**
   - Automated circular Field-of-View (FOV) detection & aspect-preserving square padding.
   - Local image quality assessment (IQA) gatekeeper (rejection/recapture flag for ungradable scans).
   - Green-channel & LAB CLAHE contrast normalization.

2. **Tier 1: Domain Harmonization & Micro-Lesion Preservation**
   - **Fourier Domain Adaptation (FDA):** Generator-free, low-frequency amplitude style alignment (<5ms latency, zero lesion hallucination risk).
   - **Residual Attention U-Net CDAE:** Predicts noise residuals ($\hat{x} = x + \alpha \cdot \Delta x$) to preserve microaneurysms (<10px) while removing sensor/Poisson noise.

3. **Tier 2: Stage-1 Multi-Label Disease Triage & Glaucoma ONH Engine**
   - Multi-label binary classification (independent Sigmoids for **Diabetic Retinopathy**, **Glaucoma**, and **Cataract**).
   - **Optic Nerve Head (ONH) ROI Specialist:** Automated Optic Disc and Cup segmentation computing vertical Cup-to-Disc Ratio (vCDR) and ISNT neuroretinal rim rule adherence.
   - Model Zoo: StrongCNN baseline, ConvNeXt-V2-Tiny with Coordinate Attention, and RETFound-LoRA.

4. **Tier 3: Stage-2 Fine-Grained DR Severity Grading**
   - Evaluates **all gradable eye scans** (eliminating cascade false-negatives from Stage 1).
   - **Default model:** ImageNet-pretrained `timm` backbone + GeM + Tri-Head (see Training section). ResViT-Pro below is kept as a compact from-scratch ablation.
   - **ResViT-Pro:** Multi-scale FPN CNN stream (stride-4 feature maps sensitive to <10px microaneurysms) coupled with SwinV2/ViT global transformer stream via Bidirectional Cross-Attention.
   - **Generalized Mean (GeM) Pooling:** Learnable $-norm pooling preventing tiny focal microaneurysms from being washed out.
   - **Tri-Head Diagnostic Layer:** CORAL/CORN ordinal logits (Grades 0–4), binary referable DR head (Grade $\ge$ 2), and continuous severity regressor.

5. **Tier 4: Ensembling, Calibration & Explainability**
   - 4-fold cross-validation ensemble + optional 8-view Dihedral Test-Time Augmentation (TTA).
   - Temperature scaling and Split Conformal Prediction (target 95% coverage predictive sets, measured on the test ensemble in `test_report.conformal_coverage`).
   - Dual Explainability: High-resolution **Grad-CAM++** for micro-lesions + **Cross-Attention Rollout** for quadrant-level involvement.

6. **Tier 5: Clinical Reporting & Doctor Dashboard**
   - **100% Offline Local Execution:** Fast inference (<500ms per bilateral pair) on laptop GPUs (RTX 3050 / 4050 6GB VRAM) with zero cloud hosting costs.
   - **Zero-Hallucination Medical Report Engine:** Deterministic templating engine based on validated vision outputs.
   - **Bilateral Patient-Level Aggregation:** Evaluates Left (OS) and Right (OD) eyes, determining patient referral priority by the worse eye.
   - **Interactive UI & 1-Click PDF:** Local dashboard with side-by-side heatmaps and printable clinical PDF export via WeasyPrint.

---

## ⚡ Training & Evaluation Workflow

All training logic lives in `src/training/` and is driven by the YAML configs; the Colab notebooks are thin drivers.

| Step | Notebook / CLI | Config | Output (mirrored to Drive) |
|---|---|---|---|
| Stage-1 triage | `colab/01_…` or `python -m src.training.cli stage1` | `configs/tier2_stage1_triage.yaml` | `stage1_multi_label_best.pth`, `stage1_metrics.json` |
| Stage-2 grading (4-fold CV) | `colab/02_…` or `python -m src.training.cli stage2 [--folds 1 2]` | `configs/tier3_stage2_grading.yaml` | `stage2_grader_fold{1..4}.pth`, `stage2_oof.npz`, `stage2_test_ensemble.npz`, `stage2_cv_metrics.json` |
| Calibration | `colab/03_…` or `python -m src.training.cli calibrate` | – | `calibration_params.json` (thresholds, temperature, conformal `q_hat`, test report) |

Key properties:

- **ImageNet-pretrained `timm` backbones** (default EfficientNet-B3) with GeM pooling and the task heads; the from-scratch `ResViTPro` / StrongCNN+ConvNeXt ensemble remain available as `arch: resvit_pro` / `arch: legacy_ensemble` for ablations.
- **Stage-1 source-shortcut fix:** in the original Stage-1 data every DR-positive image is EyePACS and every negative is ODIR. Training uses `stage1_triage_combined_splits.csv` (built automatically), which adds APTOS DR-negative and DR-positive scans and masks unknown labels. Report `auc_dr_within_source_mean`, not just `auc_dr`.
- **Glaucoma beyond ODIR:** glaucoma labels used to come only from ODIR, so v1 flagged 82% of APTOS eyes. Stage-1 now also trains on EyePACS-AIROGS-light-V2 (`python -m src.data.airogs_manifest --zip datasets/glaucoma.zip`, deduplicated), and the report threshold is 0.67 (95% specificity): 5% of APTOS flagged, 80% / 77% of AIROGS / ODIR glaucoma caught on test.
- **Stage-2 v2 adds DDR:** `python -m src.data.ddr_manifest --zip datasets/DDR.zip` prepares DDR (147 hospitals, ICDR grades); `data.extra_manifests` appends it to the APTOS manifest and training runs at 512 px. Aggregation reports the test ensemble per source, so APTOS-only results stay comparable with v1 (QWK 0.907 → 0.925 calibrated).
- **True out-of-fold predictions:** one Stage-2 model per validation fold (1–4); fold 0 is the locked test split, evaluated once per model. The four fold models are ensembled at inference.
- **Correct mixed precision:** fp16 on T4 uses a `GradScaler`; bf16 where supported.
- **Resumable:** every epoch writes a full training state (model, optimizer, EMA, scaler); finished folds are skipped, so CV can span several Colab sessions.
- **Calibration without double-dipping:** thresholds on all OOF, temperature on OOF half A, conformal on OOF half B (temperature and conformal on APTOS rows only), and everything reported on the test split with bootstrap CIs.
- **Inference parity & safety:** inference resizes exactly like the training-data writer, checkpoints load with `strict=True`, untrained modules (CDAE denoiser, ONH disc/cup U-Net) are never applied, temperature + thresholds are used at inference, and Grad-CAM++ uses real gradients. Saliency regions are not labelled as specific lesions unless a lesion-supervised model is used.

Quick local setup, smoke run (CPU, tiny), and dashboard:

```bash
pip install -e ".[dev,full]"
python -m src.training.cli stage1 --out /tmp/smoke --set model.backbone_name=efficientnet_b0 model.pretrained=false \
    data.resolution=128 data.max_train_samples=64 data.max_eval_samples=48 training.epochs=1 training.num_workers=0
pytest tests -q
streamlit run app/dashboard.py
```

### Known limitations / next steps

- Stage-2 is trained on APTOS 2019 + DDR and loses accuracy on an unseen hospital (Messidor-2, see [Results](#-results)). Next: add an EyePACS subset for more camera variety. **Messidor-2 stays an external test set** and is never used for training.
- Confidence is less reliable away from APTOS: the 95% prediction sets contain the true grade for 90.7% of Messidor-2 eyes.
- Stage-1 DR labels still partially correlate with source (EyePACS positives only); the within-source AUC is the trustworthy number.
- The ONH disc/cup U-Net, the CDAE denoiser and the lesion branch need their own labelled data (REFUGE/ORIGA, IDRiD/DDR lesion masks) before they are used clinically.

---

## 📚 Complete Architectural Blueprint

For the full forensic paper audit, mathematical formulas, and phase-by-phase implementation details, refer to:
👉 **[ARCHITECTURE_AND_WORKFLOW.md](./ARCHITECTURE_AND_WORKFLOW.md)**

---

## ⚖️ License & Disclaimer

- **Code:** released under the [MIT License](./LICENSE).
- **Datasets & trained weights:** the MIT license covers only the source code in this repository. The fundus image datasets (APTOS 2019, EyePACS, ODIR-5K and others) are **not** redistributed here (except the two credited IDRiD photographs shown in the demo, CC BY 4.0) and remain subject to their original licenses / terms of use. Model weights trained on them should be treated as subject to those same terms (several permit non-commercial research use only).
- **Not a medical device:** this is a research and educational project. It has not been clinically validated or approved by any regulatory body and must not be used to diagnose, treat or make referral decisions for real patients.
