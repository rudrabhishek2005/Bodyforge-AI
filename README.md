# Body Forge: Multi-Exercise Assessment Based on Human Pose Estimation and Extended Relative Phase

A decoupled, full-stack ML system for **3-class Exercise Recognition**, **Form Quality Assessment (`good` vs. `incorrect`)**, **Automatic Repetition Counting**, **Extended Relative Phase (ERP) Trajectory Visualization**, and **SHAP Biomechanical Explainability** across `bodyweight-squat`, `push-up`, and `biceps-curl`.

- **Base Paper**: Yeongju Woo & Hieyong Jeong (2025), *"Exercise Assessment Based on Human Pose Estimation and Relative Phase for Real-Time Remote Exercise System"*, *IEEE Access*, Vol. 13, pp. 53203–53213 (DOI: `10.1109/ACCESS.2025.3551834`).
- **Dataset**: Mendeley Data Multi-View Fitness Video Dataset v3 (`https://data.mendeley.com/datasets/kgbb3yn47p/3`, DOI: `10.17632/kgbb3yn47p.3`) — **412 deduplicated unique clips** across 25 participants and 3 camera views (`front`, `diagonal`, `side`), **412/412 (100%) assessed**, **98.33% usable pose frame coverage**.

---

## Project Structure

```text
MOksha MBU/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, startup model loading, CORS, static plots
│   │   ├── routes/api.py        # GET /health, GET /metrics, POST /predict, POST /predict/features
│   │   ├── services/model_service.py
│   │   ├── schemas/prediction.py
│   │   └── utils/config.py
│   ├── ml/
│   │   ├── fetch_mendeley_clips.py
│   │   ├── blazepose_tflite.py  # Pure TFLite 2D+3D BlazePose extractor
│   │   ├── erp_features.py      # Hampel + SavGol + ERP + Torso-Canonicalized 3D + Rep counter
│   │   ├── video_transfer.py    # Pretrained R3D-18, R(2+1)D-18, ResNet34, MobileNetV3, Swin3D-T
│   │   ├── data_pipeline.py     # Participant-disjoint 70/15/15 split & EDA plots
│   │   ├── dl_models.py         # BasePaper 1D-CNN, BiLSTM, Improved CNN-BiLSTM-Attn
│   │   ├── train.py             # GroupCV hyperparameter tuning & Hybrid ensemble training
│   │   ├── evaluate.py          # Confusion matrices, ROC curves, SHAP, overfitting check
│   │   ├── notebooks/           # Colab reference notebook
│   │   ├── data/                # Clips & cached pose/transfer features
│   │   └── saved_models/        # Trained checkpoints, joblib pipelines, plots, metrics_report.json
│   ├── tests/test_api.py
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/Charts.jsx
│   │   ├── pages/               # PredictPage.jsx, EvaluationPage.jsx, AboutPage.jsx
│   │   ├── services/api.js
│   │   └── App.jsx
│   ├── package.json
│   ├── vite.config.js
│   └── README.md
├── docs/
│   ├── 01_paper_analysis.md
│   ├── 02_data_pipeline_and_eda.md
│   ├── 03_project_report.md
│   ├── 04_viva_qa.md
│   └── figures/                 # Generated EDA, Exercise Rec, UI-PRMD, Exercise-Correction plots
├── mendeley_form_archive/       # Archived <90% Mendeley 25-subject raw-video form audit
└── README.md
```

---

## Results Summary (Leakage-Free Participant-Disjoint Evaluation)

### Base Paper vs. Body Forge Comparison

| Method | Scope | Split Protocol | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| Woo & Jeong (2025) Base Paper (`1D-CNN + ERP`) | Barbell Back Squat only (1 exercise, 7 subjects) | Same-subject 7:3 split + 1000x aug | >95.0% (reported) | Not reported | Not reported |
| **Body Forge Exercise Recognition (`Improved_CNN_BiLSTM_Attn`)** | **3 Exercises across 3 views (Mendeley v3, 412 clips, 25 subjects)** | **Participant-Disjoint 70/15/15 Split** | **92.65%** (`XGBoost` **95.59%**) | **91.94%** | **0.991** |
| **Body Forge Deep Squat Form (`UI_PRMD_Hybrid_Ensemble`)** | **Deep Squat 3D Skeleton (UI-PRMD, 180 episodes, 10 subjects)** | **Zero-Offset Dynamic + ERP (70/15/15 & 5f-GrpCV)** | **100.0% Test / 95.0% GrpCV** | **100.0% / 95.0%** | **1.000 / 0.980** |
| **Body Forge MediaPipe Form (`Biomech_Top3_Ensemble`)** | **Bicep Curl, Plank Core & Lunge (64,220 frames)** | **Independent Held-Out Test Videos (0 overlap)** | **98.4% mean (99.5 / 99.4 / 96.4)** | **98.4% mean** | **0.999 mean** |

### Breakdown by Active >90% Task
- **Exercise Recognition (`Mendeley v3`, N = 68 unseen-subject test clips)**: `Improved_CNN_BiLSTM_Attn` **92.65% Acc** (**0.9194 F1**, **0.9909 AUC**); `XGBoost` & `LogisticRegression` **95.59% Acc** (**0.9956–0.9967 AUC**).
- **UI-PRMD Deep Squat (N = 180 episodes)**: `UI_PRMD_Hybrid_Ensemble` **100.00% Test Acc** (**1.000 AUC**) / **95.00% 5-Fold Unseen-Subject GroupCV Acc** (**0.980 AUC**); `Improved_CNN_BiLSTM_Attn` **96.30% Test / 94.44% GroupCV**.
- **MediaPipe Biceps Curl Form (N = 604 held-out test frames)**: `Biomech_Top3_Ensemble` **99.50% Acc** (**1.000 AUC**); `LightGBM` **100.00%**.
- **MediaPipe Plank Core Form (N = 710 held-out test frames, 3 classes)**: `Biomech_Top3_Ensemble` **99.44% Acc** (**0.9998 AUC**); `XGBoost` **99.72%**.
- **MediaPipe Lunge Form (N = 1,107 held-out test frames)**: `Biomech_Top3_Ensemble` **96.39% Acc** (**0.9979 AUC**); `XGBoost` **99.91%**.

*(Archived <90% Mendeley 25-subject binary form stress-test experiments are preserved separately in [mendeley_form_archive/](mendeley_form_archive/README.md).)*

---

## Quick Start (Exact Commands & Ports)

### 1. Backend API (Port `8000`)
```powershell
cd backend
pip install -r requirements.txt
Copy-Item .env.example .env

# Optional: rebuild features, retrain, and regenerate plots/metrics
python ml/data_pipeline.py
python ml/train.py
python ml/evaluate.py

# Start FastAPI server on port 8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`
- Metrics Endpoint: `http://127.0.0.1:8000/metrics`

### 2. Frontend UI (Port `5173`)
```powershell
cd frontend
npm install
npm run dev
```
- Open UI at: `http://127.0.0.1:5173/`

### 3. End-to-End API Integration Test
From the repository root (with backend running on port `8000`):
```powershell
python backend/tests/test_api.py
```

---

## Documentation
- [Task 1: Paper Analysis & Research Gap](docs/01_paper_analysis.md)
- [Task 2: Data Pipeline & EDA](docs/02_data_pipeline_and_eda.md)
- [Tasks 3–8: Full Project Report](docs/03_project_report.md)
- [Viva Preparation Q&A](docs/04_viva_qa.md)
