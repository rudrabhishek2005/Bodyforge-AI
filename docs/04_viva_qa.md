# Viva Questions & Answers — Body Forge

### Q1. What is Extended Relative Phase (ERP) and why did Woo & Jeong (2025) introduce $\Delta\phi_{\text{Distance}}$ beyond standard $\Delta\phi_{\text{Angle}}$?
**Answer:** Traditional Relative Phase ($\Delta\phi_{\text{Angle}} = \varphi_A - \varphi_B$) measures only the phase synchronization angle $\arctan(\text{position}/\text{velocity})$ between two joints in normalized phase space. Two repetitions can have identical phase angles (same timing) while one repetition shrinks drastically in amplitude/velocity radius due to fatigue or shallow depth. Extended Relative Phase adds **Relative Phase Distance** ($\Delta\phi_{\text{Distance}} = \sqrt{x'_A{}^2 + v'_A{}^2} - \sqrt{x'_B{}^2 + v'_B{}^2}$), capturing amplitude/coordination magnitude differences between coupled joints (such as hip vs. knee or shoulder vs. elbow).

### Q2. Why do we smooth trajectories with Hampel + Savitzky-Golay filtering before numerical differentiation?
**Answer:** Monocular pose estimators produce occasional frame-level keypoint jumps. Computing numerical velocity $\dot{\theta} = \Delta \theta / \Delta t$ amplifies high-frequency jitter dramatically. A **Hampel filter** replaces isolated spike outliers using local Median Absolute Deviation (MAD), and a **Savitzky-Golay filter** fits local low-degree polynomials, smoothing noise while preserving peak/valley curvature needed for accurate angular velocity and repetition counting.

### Q3. Why did front-view push-ups fail in the preliminary baseline and how did Body Forge fix it?
**Answer:** In front-view push-ups, standard full-body visibility gates require clear ankles and feet, which are often occluded behind the torso, and tight tracking crops lose landmarks during rapid descent. Body Forge fixed this via a full-body aspect-aware BlazePose TFLite crop pipeline, 3D metric `pose_world_landmarks`, bilateral left/right fallback, and hip/knee distal fallback in `extract_exercise_frame()`, achieving **412/412 (100%) clip assessment** and **98.33% frame coverage**.

### Q4. Why did your participant-disjoint form accuracy sit around 60–75% (0.757–0.790 ROC-AUC) instead of Woo & Jeong's >95%?
**Answer:** Three verified methodological factors explain this honestly:
1. Woo & Jeong (2025) evaluated 1 exercise (barbell back squat) from a single fixed camera on 7 subjects, augmenting sequences 1,000x *before* a same-subject 7:3 train/test split.
2. Mendeley v3 contains 412 clips across 25 subjects, 3 diverse exercises, and 3 views (`front`, `diagonal`, `side`) with subtle uncalibrated form errors.
3. Under strict **participant-disjoint** splitting (`assert tr_p.isdisjoint(te_p)`), zero subject overlap ensures the model cannot memorize a user's shirt, background lighting, or body proportions. In fact, when subjects overlapped in an earlier clip-level split, static RGB CNNs exhibited *subject-twin inversion* (`AUC < 0.35`) and LibSVM's ungrouped internal CV inverted Platt scaling — an artifact we detected and eliminated completely.

### Q5. Explain Torso-Canonicalized 3D Metric Features (`CANON_3D_SIGNALS`). Why are they important?
**Answer:** In 2D pixel space, a measurement like lateral knee width (`knee_valgus_width`) shrinks automatically in `side` view compared to `front` view. By projecting BlazePose's metric 3D `pose_world_landmarks` onto an orthonormal torso frame (`u_up` spine, `u_lat` hip/shoulder axis, `u_fwd = u_lat × u_up`) normalized by torso length, joint deviations like knee inward collapse, elbow flare, and forward lean remain invariant to camera azimuth.

### Q6. Why do we avoid ungrouped `SVC(probability=True)` on multi-view fitness cohorts?
**Answer:** Scikit-learn's `SVC(probability=True)` runs an internal ungrouped 5-fold cross-validation inside LibSVM to fit Platt sigmoid scaling (`1 / (1 + exp(probA * f + probB))`). When multiple clips per participant exist in the training set (`good` and `incorrect` twins), ungrouped internal CV folds leak appearance across classes, causing negative CV separation that flips `probA > 0` and inverts predicted probabilities. Replacing it with regularized `LogisticRegression` and depth-constrained tree/GBDT models (`ExtraTrees`, `RandomForest`, `XGBoost`, `LightGBM`) under `StratifiedGroupKFold` prevents this failure completely.

### Q7. How does SHAP explainability validate that the form models learn real biomechanics rather than noise?
**Answer:** Running `shap.TreeExplainer` on held-out test samples confirms the top biomechanical drivers match domain physiology: hip depth & knee width ratio for **squats** (`c3d_hip_ang_q50`, `c3d_knee_width_ratio_q90`), vertical elbow-shoulder velocity & wrist height for **push-ups** (`elbow_shoulder_vertical_vel_std`, `c3d_wrist_height_q50`), and upper-arm swing velocity & curl cycle rate for **biceps curls** (`left_upper_arm_tilt_range_rate`, `left_elbow_cycle_rate`).

### Q8. How are the frontend and backend decoupled in deployment?
**Answer:** The **FastAPI** backend (`uvicorn` on port `8000`) loads all models once at startup (`lifespan` / startup event) and exposes versioned JSON/multipart endpoints (`/health`, `/metrics`, `/predict`, `/predict/features`, `/docs`) configured via `.env` and CORS middleware. The **React + Vite** frontend (port `5173`) communicates exclusively over HTTP (`fetch`) using `VITE_API_BASE_URL` with no shared Python/JS state.
