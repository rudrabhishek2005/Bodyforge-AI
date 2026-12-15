# Task 2: Data Pipeline, Deduplication & Exploratory Data Analysis (EDA)

## 1. Dataset Acquisition & Exact Integrity Audit
- **Source**: Mendeley Data Multi-View Fitness Video Dataset v3 (`https://data.mendeley.com/datasets/kgbb3yn47p/3`, DOI: `10.17632/kgbb3yn47p.3`).
- **Scope**: 3 strength-training exercises — `bodyweight-squat`, `push-up`, and `biceps-curl` — recorded across 25 participants (`subject_001` through `subject_025`) in `front`, `side`, and `diagonal` camera angles with binary quality labels (`good` vs. `incorrect`).
- **Pre-Split Deduplication**: Computing uncompressed size and CRC32 byte fingerprints (`uncompressed_size:crc32`) on the Mendeley archive identified duplicate entries across nested folders. Deduplicating *prior* to splitting yielded **412 unique video clips** (`bodyweight-squat`: 140, `push-up`: 136, `biceps-curl`: 136).

## 2. Pose Extraction & 3D Landmark Recovery
- **Extractor**: TFLite BlazePose Full-Body Landmarker (`pose_landmarker_full.task`, sampled at 100 ms intervals) extracting both normalized 2D image landmarks `(33, 4)` and metric 3D `pose_world_landmarks` `(33, 3)`.
- **Full-Body Crop & Tracking Recovery**: Enforced a clean full-body framing crop and bilateral fallback so front-view push-ups and occluded joints no longer drop clips:
  - **Assessed Clips**: **412 / 412 (100.0%)**
  - **Overall Usable Pose Frame Coverage**: **98.33%**

## 3. Class & View Distribution (Cleaned 412-Clip Dataset)

| Exercise | Good | Incorrect | Total | Front | Diagonal | Side | Missing Feature Fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bodyweight-squat` | 70 | 70 | 140 | 50 | 48 | 42 | 0.0001 |
| `push-up` | 68 | 68 | 136 | 46 | 48 | 42 | 0.0010 |
| `biceps-curl` | 68 | 68 | 136 | 48 | 48 | 40 | 0.0176 |
| **Total** | **206** | **206** | **412** | **144** | **144** | **124** | — |

## 4. Leakage-Free Participant-Disjoint Split (Seed = 42)
To prevent *subject-twin leakage* (where a subject's `good` and `incorrect` clips recorded in identical clothing/room appear in different splits), all 25 unique participants were partitioned strictly cleanly into disjoint Train (~70%, 17 subjects), Validation (~15%, 4 subjects), and Test (~15%, 4 subjects) sets (`assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)`):

| Exercise | Train Clips | Validation Clips | Test Clips | Class Balance (Good / Incorrect) |
|---|---:|---:|---:|---|
| `bodyweight-squat` | 92 | 24 | 24 | Exact 50 / 50 in every split |
| `push-up` | 90 | 22 | 24 | Exact 50 / 50 in every split |
| `biceps-curl` | 92 | 24 | 20 | Exact 50 / 50 in every split |
| **Total** | **274** | **70** | **68** | **Zero participant or clip overlap** |

## 5. Signal Filtering, Preprocessing & Augmentation
1. **Trajectory Denoising**: Every landmark angle and spatial trajectory passes through a **Hampel outlier filter** ($5$-frame window, $3\sigma$ MAD) followed by a **Savitzky-Golay polynomial smoother** (window $7$, polyorder $2$).
2. **Feature Engineering**:
   - **Extended Relative Phase (ERP)**: Computes phase portraits $(\varphi, \dot{\varphi})$ scaled robustly via IQR + $[-1, 1]$ normalization, yielding both $\Delta\phi_{\text{Angle}}$ and $\Delta\phi_{\text{Distance}}$ across exercise-specific joint couplings (`hip-knee`, `knee-ankle`, `shoulder-elbow`, `elbow-torso`).
   - **Torso-Canonicalized 3D Metric & Phase-Contrast Features**: Projects world 3D landmarks into a torso-aligned local frame (`u_lat`, `u_up`, `u_fwd`) and computes quantiles, velocities, and bottom-vs-top phase differences (`lo_phase`, `hi_phase`, `phase_diff`) so knee valgus, hip sag, torso lean, and elbow flare remain view-consistent.
3. **Zero-Leakage Scaling & Augmentation**: `SimpleImputer(strategy="median")`, `VarianceThreshold`, `RobustScaler`, `SelectKBest(f_classif)`, channel standardization, and sequence augmentations (time jitter, mild Gaussian sensor noise, temporal crop/shift) are fit/applied **strictly inside the training fold**.

![EDA Overview](figures/eda_overview.png)
