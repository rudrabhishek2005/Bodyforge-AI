# Body Forge Backend (FastAPI + PyTorch + BlazePose + ERP)

Decoupled inference and evaluation API for **Body Forge: Multi-Exercise Assessment Based on Human Pose Estimation and Extended Relative Phase**.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env
```

## Run Training & Evaluation Pipeline
```bash
python ml/train.py
python ml/evaluate.py
```

## Start API Server (Port 8000)
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `GET http://127.0.0.1:8000/health`
- Evaluation Metrics: `GET http://127.0.0.1:8000/metrics`
- Video Inference: `POST http://127.0.0.1:8000/predict`
- Feature Inference: `POST http://127.0.0.1:8000/predict/features`
