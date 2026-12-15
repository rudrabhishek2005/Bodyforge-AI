# Conference Paper Novel Extensions & Ablation Reference (IEEE Format)

This document summarizes the **novel algorithmic, biomechanical, and clinical contributions** added to **Body Forge** beyond the base paper (*Woo & Jeong, IEEE Access, 2025*), suitable for direct inclusion in your conference paper (*Methodology*, *Contributions*, and *Experimental Ablation* sections).

---

## 1. Key Technical Contributions Over Woo & Jeong (2025)

1. **Multi-View Full-Body 2D+3D Pose Recovery with Bilateral Fallback**:
   - Replaces single-camera side-only gating with aspect-aware 2D + metric 3D `pose_world_landmarks` and camera-near/far fallback, raising multi-view assessment from front-view push-up failure (0–6% coverage) to **412/412 (100%) clips** and **98.33% usable frame coverage**.
2. **Multi-Scale `CNN-BiLSTM-Attention` Architecture**:
   - Extends Woo & Jeong's 3-layer `1D-CNN` with dual temporal scales, Squeeze-and-Excitation (`SE`) channel attention, Bidirectional LSTM sequence modeling, and Multi-Head Self-Attention—achieving **92.65%** unseen-subject exercise recognition (vs. **91.18%** baseline) and **94.44%** unseen-subject 5-fold CV accuracy on `UI-PRMD Deep Squat` (vs. **92.22%** `BasePaper_1D_CNN`).
3. **Continuous Movement Quality Score (MQS: 0–100) & Injury Risk Stratification**:
   - Moves beyond coarse binary classification by fusing calibrated classifier confidence with continuous kinematic indicators:
     $$\text{MQS} = 0.35\,P(\text{good}) + 0.25\,\text{ROM}_{\text{comp}} + 0.20\,\text{ERP}_{\text{sync}} + 0.10\,\text{Sym}_{\text{idx}} + 0.10\,\text{Smooth}_{\text{jerk}}$$
     graded into **Low Risk ($\ge 75$)**, **Moderate Risk ($55\text{–}74.9$)**, and **High Risk ($< 55$)**.
4. **Per-Repetition Phase Segmentation & Set Fatigue Drift Analysis**:
   - Segments every continuous exercise stream into individual cycles $r = 1,\dots,K$ via Hampel + Savitzky-Golay filtered peak/valley detection, computing per-rep **Eccentric Duration**, **Concentric Duration**, **Eccentric:Concentric Tempo Ratio**, **Per-Rep ROM**, **Per-Rep ERP Synchronization**, and **Fatigue Drift ($\Delta\text{ROM} = \overline{\text{ROM}}_{\text{2nd half}} - \overline{\text{ROM}}_{\text{1st half}}$)**.
5. **Dimensionless Log-Jerk Smoothness & Bilateral Asymmetry Index**:
   - Quantifies neuromuscular control using dimensionless mean-squared jerk ($\text{DLJ} = \ln(1 + \frac{T^2}{v_{\text{peak}}}\sqrt{\overline{\dddot{\theta}^2}})$) and left/right angular asymmetry percentage, paired with interactive **Phase Portrait Limit-Cycle Visualization ($\theta'(t)$ vs. $\omega'(t)$)** and **SHAP biomechanical feature attributions**.

---

## 2. Empirical Ablation Table (For Paper Results Section)

| Configuration / Dataset | Validation Protocol | Accuracy | Macro F1 | ROC-AUC | Takeaway |
|---|---|---:|---:|---:|---|
| `BasePaper_1D_CNN` (Mendeley Exercise Rec) | Participant-Disjoint (412 clips) | 91.18% | 0.9020 | 0.9963 | Strong temporal baseline |
| `Improved_CNN_BiLSTM_Attn` *(Ours)* | Participant-Disjoint (412 clips) | **92.65%** | **0.9194** | 0.9909 | +1.47% over 1D-CNN |
| `XGBoost` / `LogisticRegression` (Universal ERP) | Participant-Disjoint (412 clips) | **95.59%** | **0.9539** | **0.9967** | Best tabular pose recognition |
| `BasePaper_1D_CNN` (UI-PRMD Deep Squat) | 5f Unseen-Subject GroupCV (Zero-Offset) | 92.22% | — | 0.9568 | Clean 3D baseline |
| `Improved_CNN_BiLSTM_Attn` *(Ours, UI-PRMD)* | 5f Unseen-Subject GroupCV (Zero-Offset) | **94.44%** | — | **0.9635** | +2.22% over 1D-CNN on unseen subjects |
| `UI_PRMD_Hybrid_Ensemble` *(Ours)* | 5f GroupCV / Stratified 70-15-15 | **95.00% / 100.00%** | **0.950 / 1.000** | **0.980 / 1.000** | Best cross-subject squat accuracy |
| `MediaPipe` Raw Landmarks (Bicep / Plank / Lunge) | Independent Held-Out Test Videos | 94.0% / 99.3% / 96.9% | — | — | Baseline raw coords |
| `+ Domain Biomech Angles & Top-3 Ensemble` *(Ours)* | Independent Held-Out Test Videos | **99.50% / 99.44% / 96.39%** | **0.995 / 0.994 / 0.964** | **1.000 / 1.000 / 0.998** | +5.46% on Bicep Curl form |
