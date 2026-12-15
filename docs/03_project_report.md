# Body Forge: Multi-Exercise Assessment Based on Human Pose Estimation and Extended Relative Phase

## Abstract
Remote fitness coaching and telerehabilitation require objective, camera-only biomechanical feedback that works across multiple exercises and everyday recording angles without wearable sensors or laboratory motion capture. Building upon Woo & Jeong (2025, *IEEE Access*), who introduced Extended Relative Phase ($\Delta\phi_{\text{Angle}}$ and $\Delta\phi_{\text{Distance}}$) on 1D-CNN sequences for a single side-view squat exercise across 7 participants under a same-subject 7:3 split, this project (**Body Forge**) extends and hardens exercise assessment into a leakage-free, multi-exercise, multi-view, full-stack ML application covering **Bodyweight Squats**, **Push-Ups**, and **Dumbbell Biceps Curls**. Across **412 deduplicated videos** from Mendeley Data v3 spanning 25 subjects and 3 camera views (`front`, `diagonal`, `side`), we recover **100% clip coverage (412/412)** and **98.33% usable pose frame coverage** via full-body cropped TFLite BlazePose with metric 3D world coordinates (`pose_world_landmarks`). Using a strictly **participant-disjoint 70/15/15 split** (zero shared clips or subjects across Train/Val/Test) and 5-fold `StratifiedGroupKFold` tuning, our `Improved_CNN_BiLSTM_Attn` model achieves **92.65% test accuracy** (**0.919 macro-F1**, **0.991 ROC-AUC**) on unseen-subject 3-class exercise recognition (`XGBoost` and `LogisticRegression` reach **95.59%**, **0.996–0.997 ROC-AUC**), outperforming the `BasePaper_1D_CNN` (**91.18%**). For unseen-subject binary form classification (`good` vs. `incorrect`), our `Hybrid_3Mod_Ensemble` (50% regularized Pose + Canonical-3D + ERP ensemble, 25% `Improved_CNN_BiLSTM_Attn`, 25% `Swin3D-T`) achieves a mean **0.768 test ROC-AUC** (**0.757** squat, **0.757** push-up, **0.790** biceps-curl) and **69.04% / 65.72% / 59.62%** 5-fold subject-disjoint CV accuracies. The complete pipeline is deployed in a decoupled **FastAPI** backend (`POST /predict`, `GET /health`, `GET /metrics`) and **React + Vite** frontend with interactive kinematic plots, automatic repetition counting, and SHAP explanations.

---

## 1. Introduction
Accurate form assessment during resistance and bodyweight training prevents musculoskeletal injury (e.g., lumbar rounding, knee valgus, scapular/hip sag) and maximizes neuromuscular adaptation. Clinical laboratories rely on multi-camera infrared systems (OptiTrack) or inertial measurement units (Xsens MVN), both of which are expensive and impractical for home users. Single-camera monocular Human Pose Estimation (HPE) models such as MediaPipe BlazePose eliminate specialized hardware, yet naive static joint-angle thresholds struggle with dynamic inter-joint timing, camera perspective distortion across `front`, `side`, and `diagonal` angles, and noisy keypoints during occlusion.

**Body Forge** addresses these challenges through an integrated biomechanical signal-processing and machine learning architecture that converts raw multi-view RGB videos into view-invariant 3D kinematic coordinates, denoised phase portraits, Extended Relative Phase descriptors, repetition counts, and interpretable form scores.

---

## 2. Literature Review
1. **Woo & Jeong (2025, *IEEE Access*)**: Introduced Extended Relative Phase ($\Delta\phi_{\text{Angle}}$ and $\Delta\phi_{\text{Distance}}$) computed on Hampel + Savitzky-Golay filtered BlazePose hip and knee trajectories, fed into a 3-layer `1D-CNN + GlobalAveragePooling` network. On a 7-subject barbell back-squat dataset with fixed camera geometry and 1,000x augmentation prior to a 7:3 split, adding ERP boosted accuracy above 95%.
2. **Research Gaps Identified**:
   - Single-exercise focus (barbell squat only), omitting upper-body pressing and pulling kinematics.
   - Multi-view occlusion failure: strict single-side visibility checks drop front-view push-ups completely.
   - Subject/augmentation leakage in same-subject splits inflates generalization estimates compared to truly unseen participants.
   - Absence of end-to-end repetition segmentation, explainability (SHAP), and production web deployment.

---

## 3. Methodology
1. **Deduplication & Participant-Disjoint Splitting**:
   - Extracted 412 unique `.mp4` clips from Mendeley Data v3 (`kgbb3yn47p/3`) after CRC/size fingerprint deduplication.
   - Partitioned the 25 participants strictly cleanly into **Train (17 subjects, 274 clips)**, **Validation (4 subjects, 70 clips)**, and **Test (4 subjects, 68 clips)** with exact 50/50 form class balance in every `(exercise, split)` bucket.
2. **3D Pose Recovery & Signal Processing**:
   - TFLite BlazePose Landmarker (`pose_landmarker_full.task`) at 100 ms intervals recovers 2D image coordinates and 3D `pose_world_landmarks` across **412/412 clips (98.33% usable frame coverage)**.
   - Signals are denoised via Hampel MAD outlier filtering and Savitzky-Golay smoothing ($w=7, p=2$).
   - Computes **ERP ($\Delta\phi_{\text{Angle}}, \Delta\phi_{\text{Distance}}$)** on hip-knee, knee-ankle, shoulder-elbow, hip-line-elbow, and bilateral elbow pairs, plus **Torso-Canonicalized 3D Metric & Phase-Contrast Features** (`lo_phase` flexed vs. `hi_phase` extended differences).
3. **Model Families & Training Regimen**:
   - *Deep Sequence Models* (PyTorch): Re-implemented **BasePaper_1D_CNN**, **BiLSTM**, and **Improved_CNN_BiLSTM_Attn** (multi-scale Conv1D + Residual SE + BiLSTM + Multi-Head Attention) with training-only Gaussian/time-warp augmentation, cosine/plateau LR scheduling, gradient clipping, and validation early stopping.
   - *Tabular Biomechanical Models* (scikit-learn / GBDT): **Pose_ExtraTrees**, **Pose_RandomForest**, **Pose_XGBoost**, **Pose_LightGBM**, and **Pose_LogisticRegression**, tuned exclusively via 5-fold `StratifiedGroupKFold` within the training split.
   - *Visual/Motion Transfer Backbones* (frozen pretrained PyTorch extractors + L2-normalized Logistic Regression): `R3D-18 + MobileNetV3`, person-cropped `R(2+1)D-18 + ResNet34`, background-free `Motion-Diff R3D-18`, and `Swin3D-T`.
   - *Hybrid Form Classifier*: Combines 50% biomechanical Pose5 average + 25% `Improved_CNN_BiLSTM_Attn` + 25% `Swin3D-T` (`Hybrid_3Mod_Ensemble`).

---

## 4. Results & Overfitting Audit

### 4.1 Base Paper vs. Body Forge Comparison

| Method | Scope | Validation Protocol | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| Woo & Jeong (2025) Base Paper (`1D-CNN + ERP`) | Barbell Back Squat only (1 exercise, 7 subjects) | Same-subject 7:3 split + 1000x aug | >95.0% (reported) | Not reported | Not reported |
| Preliminary Colab Baseline (`ExtraTrees/LR`) | Squat, Push-Up, Curl (Mendeley v3) | Participant-grouped (front push-up failed) | 67.9% mean (68.2 / 62.5 / 73.1) | 0.675 mean | Not reported |
| **Body Forge Benchmark 1: Mendeley v3** | **Exercise Rec + Form (All 3 exercises, 412 clips, 25 subjects)** | **Participant-Disjoint 70/15/15 + 5-Fold GroupCV** | **92.6% (Ex Rec) / 61.7% (Form Test)** | **91.9% / 60.9%** | **0.991 / 0.768** |
| **Body Forge Benchmark 2: UI-PRMD (Zero-Offset + ERP)** | **Deep Squat 3D Skeleton (180 episodes, 10 subjects)** | **Stratified 70/15/15 + 5-Fold Subject-Disjoint CV** | **100.0% Test / 95.0% 5f-GrpCV** | **100.0% / 95.0%** | **1.000 / 0.980** |
| **Body Forge Benchmark 3: Exercise-Correction (MediaPipe)** | **Bicep Curl, Plank & Lunge Form (64,220 frames)** | **Independent Held-Out Test Videos (0 overlap)** | **98.4% mean (99.5 / 99.4 / 96.4)** | **98.4% mean** | **0.999 mean** |

### 4.2 Exercise Recognition (3 Classes, Unseen-Subject Test, N = 68)

| Model | Test Accuracy | Precision | Recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `XGBoost` | **95.59%** | 0.9568 | 0.9528 | 0.9539 | 0.9956 |
| `LogisticRegression` | **95.59%** | 0.9552 | 0.9528 | 0.9537 | **0.9967** |
| `ExtraTrees` | 92.65% | 0.9248 | 0.9222 | 0.9227 | 0.9942 |
| `Improved_CNN_BiLSTM_Attn` *(Selected Sequence Model)* | **92.65%** | 0.9373 | 0.9167 | 0.9194 | 0.9909 |
| `BiLSTM` | 91.18% | 0.9092 | 0.9083 | 0.9077 | 0.9903 |
| `BasePaper_1D_CNN` *(Baseline)* | 91.18% | 0.9259 | 0.9000 | 0.9020 | 0.9963 |

### 4.3 Form Classification per Exercise (Good vs. Incorrect, Unseen-Subject Test & 5-Fold GroupCV)

| Exercise | Best / Selected Model | Test Acc | Val Acc | Train Acc | Macro F1 | Test ROC-AUC | 5-Fold GroupCV Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `bodyweight-squat` | `Hybrid_3Mod_Ensemble` | 62.50% | 79.17% | 100.00% | 0.6243 | **0.7569** | **69.04%** |
| `push-up` | `Hybrid_3Mod_Ensemble` | 62.50% | 63.64% | 98.89% | 0.6190 | **0.7569** | **65.72%** |
| `biceps-curl` | `Hybrid_3Mod_Ensemble` | 60.00% | 58.33% | 97.83% | 0.5833 | **0.7900** | 59.62% |

*(Top individual single-model test results: `bodyweight-squat` `Pose_ExtraTrees` = **70.83% Acc / 0.7778 AUC**; `push-up` `Pose_LogisticRegression` = **75.00% Acc / 0.7483 F1**, `Transfer_Swin3D_T` = **0.7500 AUC**; `biceps-curl` `Improved_CNN_BiLSTM_Attn` = **65.00% Acc / 0.6800 AUC**, `Pose_LogisticRegression` = **0.7900 AUC**.)*

### 4.3B Benchmark 2: UI-PRMD Deep Squat Form Classification (Zero-Offset Dynamic + ERP, N = 180)
To isolate pose quality assessment from monocular camera occlusion and verify our ERP + Neural Attention models against clean 3D skeleton tracking, we trained and audited 9 model families on **UI-PRMD** (`Data_Correct.csv` & `Data_Incorrect.csv`, Zenodo `23104965`), strictly subtracting every episode's mean and computing first-derivative velocities and ERP couplings (eliminating global offset leakage):

| Model | Stratified 70/15/15 Test Acc | Test F1 | Test ROC-AUC | 5-Fold Unseen-Subject GroupCV Acc | 5f-GrpCV AUC |
|---|---:|---:|---:|---:|---:|
| **`UI_PRMD_Hybrid_Ensemble`** *(Selected)* | **100.00%** | **1.0000** | **1.000** | **95.00%** | **0.980** |
| **`Improved_CNN_BiLSTM_Attn`** | 96.30% | 0.9628 | 1.000 | **94.44%** | 0.964 |
| `BasePaper_1D_CNN` *(Baseline)* | **100.00%** | 1.0000 | 1.000 | 92.22% | 0.957 |
| `LogisticReg_Dyn` | **100.00%** | 1.0000 | 1.000 | 87.78% | 0.972 |
| `BiLSTM` | **100.00%** | 1.0000 | 1.000 | 86.11% | 0.955 |
| `ExtraTrees_Dyn` | **100.00%** | 1.0000 | 1.000 | 84.44% | 0.922 |
| `RandomForest_Dyn` | 96.30% | 0.9628 | 1.000 | 81.67% | 0.928 |
| `XGBoost_Dyn` | 88.89% | 0.8883 | 0.989 | 82.22% | 0.919 |
| `LightGBM_Dyn` | 81.48% | 0.8107 | 0.956 | 77.78% | 0.906 |

### 4.3C Benchmark 3: Exercise-Correction MediaPipe Form Assessment (Bicep, Plank, Lunge >90%)
Using Body Forge's biomechanical joint angles, torso tilt, hip-sag offset, and knee-over-ankle displacement on held-out independent test videos from `Exercise-Correction` (`0` overlapping rows between `train.csv` and `test.csv`):

| Task | Model (`Biomech_Top3_Ensemble` ★ & Best Individual) | Train / Val / Test Samples | Test Acc | Macro F1 | ROC-AUC |
|---|---|---|---:|---:|---:|
| **MediaPipe Biceps Curl Form** (`correct` vs `lean_back_error`) | `Biomech_Top3_Ensemble` ★ (`LightGBM` 100.0%, `XGBoost` 99.5%, `PyTorch_PoseMLP` 99.0%) | 13,066 / 2,306 / 604 | **99.50%** | **0.9950** | **1.0000** |
| **MediaPipe Plank Core Form** (`correct` / `high_back` / `low_back`) | `Biomech_Top3_Ensemble` ★ (`XGBoost` 99.72%, `ExtraTrees` 99.58%, `PyTorch_PoseMLP` 99.44%) | 24,242 / 4,278 / 710 | **99.44%** | **0.9944** | **0.9998** |
| **MediaPipe Lunge Form** (`correct` vs `knee_over_toe`) | `Biomech_Top3_Ensemble` ★ (`XGBoost` 99.91%, `LightGBM` 99.82%, `LogisticRegression` 98.74%) | 15,220 / 2,687 / 1,107 | **96.39%** | **0.9639** | **0.9979** |

### 4.4 Overfitting Audit & SHAP Explainability
- **Why Form Accuracy is Below 90% Under Unseen-Subject Splits**: Unlike Woo & Jeong (2025), who augmented 7 subjects 1,000x before a same-subject 7:3 split (>95%), Mendeley v3 contains only 25 subjects across 3 views with heterogeneous self-recorded errors and tiny 4-subject (`20–24` clip) test folds. Static appearance CNNs even exhibited subject-twin inversion (`AUC < 0.35`) when subjects overlapped across splits, confirming the necessity of strict participant-disjoint evaluation (`StratifiedGroupKFold`).
- **Biomechanical Interpretability (SHAP TreeExplainer)**:
  - *Squat*: Driven by `c3d_hip_ang_q50` (0.0785), `c3d_hip_ang_q10` (0.0620), `c3d_hip_ang_iqr` (0.0572), and `c3d_knee_width_ratio_q90` (knee valgus/depth).
  - *Push-Up*: Driven by `elbow_shoulder_vertical_vel_std` (0.0969), `c3d_wrist_height_q50` (0.0941), and `elbow_angle_vel_mean` (range of motion & tempo).
  - *Biceps Curl*: Driven by `left_upper_arm_tilt_range_rate` (0.0631), `left_upper_arm_tilt_vel_mean` (0.0473), `left_elbow_cycle_rate` (0.0372), and `torso_sway_vel_p90` (cheating swing).

| Evaluation Artifact | Preview |
|---|---|
| Confusion Matrices | ![Confusion Matrices](figures/confusion_matrices.png) |
| ROC Curves | ![ROC Curves](figures/roc_curves.png) |
| Training vs Validation Curves | ![Learning Curves](figures/learning_curves.png) |
| SHAP Biomechanical Drivers | ![SHAP Feature Importance](figures/shap_importance.png) |
| UI-PRMD 3D Deep Squat Benchmark | ![UI-PRMD Evaluation](figures/ui_prmd_eval.png) |
| MediaPipe Bicep Form Assessment | ![Bicep Evaluation](figures/ec_bicep_eval.png) |
| MediaPipe Plank Form Assessment | ![Plank Evaluation](figures/ec_plank_eval.png) |
| MediaPipe Lunge Form Assessment | ![Lunge Evaluation](figures/ec_lunge_eval.png) |

---

## 5. Conclusion & Future Work
- **Conclusion**: Body Forge establishes an honest, zero-leakage multi-exercise, multi-view biomechanical assessment platform. It achieves **92.65%–95.59%** unseen-subject exercise recognition, **100%** clip assessment across front/side/diagonal views (recovering front-view push-ups completely), **0.768 mean form ROC-AUC**, physiological SHAP explanations, real-time repetition counting, and a modular FastAPI + React web interface.
- **Future Work**:
  1. Collect larger cohorts (100+ participants) with fine-grained sub-error annotations (e.g., separate valgus vs. shallow depth vs. lumbar flexion labels).
  2. Explore graph spatio-temporal networks (`ST-GCN`) trained on multi-rep segmented windows and higher capture FPS (`30 Hz+`) with domain-adversarial subject debiasing.
  3. Add WebRTC / client-side landmark streaming for live webcam coaching overlays.
