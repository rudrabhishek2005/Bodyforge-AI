# Archived Mendeley Data v3 Form-Classification Audit (<90%)

This folder archives the experimental scripts, reports, and figures from evaluating **binary `good` vs. `incorrect` form classification** solely on the **Mendeley Data v3** 25-subject multi-view video dataset (`bodyweight-squat`: 140 clips, `push-up`: 136 clips, `biceps-curl`: 136 clips).

## Why These Artifacts Were Archived Separately
Under strict leakage-free `GroupKFold(participant)` evaluation across all tested methods (2D+3D BlazePose + ERP, Torso-Canonicalized 3D, Camera-Near/Far ordering, rep + 32-frame windowing with 18,667 samples, 10x augmentation, GBDT/Trees, PyTorch `CNN_BiLSTM`, spatiotemporal video backbones, and OOF calibrated stacking), unseen-subject form accuracy on these 412 raw videos plateaus at **60%–75%**:
- `high_sample_pipeline.py` (`2×5` repeated `GroupKFold`): `bodyweight-squat` **70.36%** (`Win_ExtraTrees`, 0.754 AUC), `push-up` **68.75%** (`Clip_ExtraTrees`, 0.721 stacked AUC), `biceps-curl` **64.34%** (`ExtraTrees`, 0.689 AUC).
- Root gaps: small 25-subject cohort, heterogeneous error types merged under one `incorrect` label, and 10 FPS monocular side-view limb occlusion.

Note that **Mendeley v3 Exercise Recognition** (**92.65%–95.59%** Test Accuracy, **0.991–0.997 AUC**) exceeds the >90% target cleanly and remains active in the main pipeline alongside **UI-PRMD Deep Squat (100.0% / 95.0% GrpCV)** and **Exercise-Correction MediaPipe (99.5% Bicep / 99.4% Plank / 96.4% Lunge)**.
