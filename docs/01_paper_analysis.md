# Task 1: Base Paper Analysis & Research Gap Identification

## 1. Base Paper Overview
- **Title**: *Exercise Assessment Based on Human Pose Estimation and Relative Phase for Real-Time Remote Exercise System*
- **Authors**: Yeongju Woo and Hieyong Jeong (Chonnam National University, Republic of Korea)
- **Publication**: *IEEE Access*, Vol. 13, pp. 53203–53213, 2025 (DOI: `10.1109/ACCESS.2025.3551834`)
- **Dataset (Base Paper)**: Private barbell back-squat dataset collected from 7 non-professional participants performing 3 sets of 20 squats (15 kg bar) captured via a fixed iPhone 12 Pro (1920×1080, 30 fps, distance 380 ± 5 cm, height 130 cm).

---

## 2. Problem Statement
Traditional strength and exercise quality assessment methods either:
1. Rely on subjective visual evaluation or 1-Repetition Maximum (1RM) testing (up to 36% intra-athlete variance), or
2. Require intrusive wearable IMU sensors (e.g., Xsens MVN with 17 sensors) or calibrated multi-camera infrared motion capture (e.g., OptiTrack) confined to laboratories.

Single-camera RGB Human Pose Estimation (HPE) solves the hardware barrier for static poses (e.g., yoga), **but fails to capture dynamic coordination and movement velocity** unless time-series derivatives and inter-joint coupling are explicitly modeled.

---

## 3. Base Paper Methodology & Architecture

### 3.1 Pose & Signal Processing Pipeline
1. **Landmark Extraction**: MediaPipe **BlazePose GHUM** extracts 33 3D skeletal keypoints `(x, y, z)` per RGB frame (99 raw coordinates; 8 key joints selected for squat analysis).
2. **Noise Filtering**:
   - **Hampel Filter**: Removes pixel-jitter spike outliers using local median and Median Absolute Deviation (MAD).
   - **Savitzky-Golay Filter**: Fits low-degree local polynomials to smooth trajectories while preserving peak/trough kinematics.
3. **Phase Portrait & Extended Relative Phase (ERP)**:
   - Joint angles $\phi$ and angular velocities $\omega = \dot{\phi}$ are normalized using robust interquartile scaling and MinMax rescaling to $[-1, 1]$.
   - **Phase Angle**: $\varphi_x(t) = \arctan\left(\frac{x(t)}{\dot{x}(t)}\right)$ (plotting displacement over velocity to eliminate the $90^\circ$ phase shift).
   - **Relative Phase Angle ($\Delta\phi_{\text{Angle}}$)**: $\Delta\phi_{\text{Angle}} = \varphi_{\text{hip}} - \varphi_{\text{knee}}$.
   - **Relative Phase Distance ($\Delta\phi_{\text{Distance}}$)** *(Base Paper Contribution)*:
     $$\varphi^{PD}_i = \sqrt{(\varphi'_i)^2 + (\omega'_i)^2}, \qquad \Delta\phi_{\text{Distance}} = \varphi^{PD}_{\text{hip}} - \varphi^{PD}_{\text{knee}}$$
     This captures amplitude/intensity consistency even when phase angles match but trajectory radius shrinks under fatigue.

### 3.2 Deep Learning Architecture (1D-CNN + GAP)
- **Input Tensor**: `(1300, f)` where `f ∈ {8, 10, 12}` (hip/knee $\theta, \omega$ + optional $\Delta\phi_{\text{Angle}}$ and $\Delta\phi_{\text{Distance}}$).
- **Backbone**:
  - `Conv1D(filters=128, kernel_size=9)` → `BatchNorm` → `ReLU` → `Dropout(0.3)`
  - `Conv1D(filters=256, kernel_size=6)` → `BatchNorm` → `ReLU` → `Dropout(0.4)`
  - `Conv1D(filters=128, kernel_size=3)` → `BatchNorm` → `ReLU` → `Dropout(0.5)`
  - `GlobalAveragePooling1D` → `Dense(num_classes, softmax)`
- **Training Configuration**: 20 epochs, Adam (`lr=0.001`), `ReduceLROnPlateau` (factor `0.5`, patience `4`), `EarlyStopping`, Stratified K-Fold, 7:3 train/test split, 1,000 synthetic augmentations (physiological perturbation + Gaussian noise + time stretching/contraction) per participant.

### 3.3 Reported Results
- Adding both $\Delta\phi_{\text{Angle}}$ and $\Delta\phi_{\text{Distance}}$ (12 features) yielded **>95% classification accuracy** across 4 proficiency levels (*professionals, pretty good, weak physical strength, need more experience*), substantially outperforming raw angles/velocities alone when distinguishing beginners and fatigued lifters.

---

## 4. Identified Research Gaps
1. **Single-Exercise Scope**: Validated only on barbell back squats; upper-body and multi-planar exercises (push-ups, dumbbell biceps curls) have distinct kinematic chains and occlusion profiles.
2. **Rigid Laboratory Camera Setup**: Fixed 380 cm distance and 130 cm camera height; does not generalize to multi-view (front, side, diagonal) home/remote recordings.
3. **Augmentation-Before-Split Leakage**: Generating 1,000 perturbed sequences per subject *prior* to a 7:3 train/test split allows subject-specific kinematic signatures to appear in both training and test splits.
4. **Pose Extraction Fragility in Multi-View Videos**: Strict single-side landmark visibility gating fails on front-view push-ups and diagonal-view squats (observed in our preliminary Colab benchmark where front-view push-ups had 0–6% coverage and held-out accuracy dropped to 62.5%–73.1%).
5. **No End-to-End Multi-Task Pipeline**: Base paper lacks automatic exercise recognition, repetition counting, explainability (SHAP/feature attribution), and a deployable web system.

---

## 5. Proposed Improvements (Body Forge)
1. **Multi-Exercise & Multi-View Benchmark**: Evaluate on the public **Mendeley v3 Multi-View Fitness Video Dataset** (`10.17632/kgbb3yn47p.3`) spanning **Bodyweight Squats**, **Standard Push-Ups**, and **Standing Alternating Dumbbell Biceps Curls** across `front`, `side`, and `diagonal` views.
2. **3D World Landmarks + Bilateral View-Robust Pose Recovery**: Fuse MediaPipe 2D image landmarks and metric 3D `pose_world_landmarks` with bilateral fallback and adaptive visibility interpolation so front/diagonal push-ups and curls are accurately tracked without dropping views.
3. **Full Extended Relative Phase (ERP) + Biomechanical Trajectory Features**: Compute Hampel + Savitzky-Golay filtered joint angles, angular velocities, $\Delta\phi_{\text{Angle}}$, $\Delta\phi_{\text{Distance}}$, phase-conditioned quantiles, and cycle periodicity descriptors across multi-joint couplings.
4. **Leakage-Free Data Protocol & Multi-Model Architecture Comparison**:
   - Exact CRC/size duplicate video deduplication *before* splitting.
   - Stratified Train/Val/Test split with fixed seed (`42`) where all scalers, imputers, SMOTE/oversampling, and sequence augmentations run *strictly inside* the training set (plus a secondary Participant-Grouped benchmark for honest generalization auditing).
   - Systematic comparison across **Base Paper 1D-CNN**, **BiLSTM**, **CNN-BiLSTM + Attention**, **XGBoost**, **LightGBM**, **ExtraTrees**, **SVM (RBF)**, and a **Calibrated Stacking Ensemble**.
5. **Automatic Repetition Counting & Full-Stack Deployment**: Peak/trough cycle segmentation on filtered primary joint angles integrated into a decoupled **FastAPI** backend and **React + Vite** frontend with SHAP explainability and evaluation dashboards.
