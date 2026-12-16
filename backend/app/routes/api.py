"""API routes for health, metrics, and exercise form prediction."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.schemas.prediction import (
    FeaturePredictRequest,
    HealthResponse,
    MetricsResponse,
    PredictResponse,
)
from app.services.model_service import model_service
from app.utils.config import settings
from ml.erp_features import EXERCISES

router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_service.models_loaded else "degraded",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_loaded=model_service.models_loaded,
        pose_model_available=settings.pose_model_file.exists(),
        loaded_exercises=list(model_service.form_bundles.keys()),
        device=str(model_service.device),
    )


@router.get("/models/pose_landmarker_full.task", tags=["System"])
def get_pose_landmarker_model():
    pose_path = settings.pose_model_file
    if not pose_path.exists():
        raise HTTPException(status_code=404, detail="Pose landmarker model file not found.")
    return FileResponse(str(pose_path), media_type="application/octet-stream", filename="pose_landmarker_full.task")


@router.get("/metrics", response_model=MetricsResponse, tags=["Evaluation"])
def get_metrics() -> MetricsResponse:
    if not model_service.metrics_report:
        raise HTTPException(status_code=503, detail="Evaluation metrics not yet generated. Run training first.")
    return MetricsResponse(**model_service.metrics_report)


@router.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_exercise_video(
    file: UploadFile = File(..., description="Exercise video file (.mp4, .mov, .avi, .webm)"),
    exercise: Optional[str] = Form(default=None, description="Optional exercise hint: bodyweight-squat, push-up, or biceps-curl"),
) -> PredictResponse:
    if not model_service.models_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")

    if exercise is not None and exercise.strip() == "":
        exercise = None
    if exercise is not None and exercise not in EXERCISES:
        raise HTTPException(status_code=400, detail=f"Invalid exercise '{exercise}'. Must be one of {EXERCISES}.")

    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported video format '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    upload_dir = settings.upload_dir_path
    upload_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_MB} MB limit.")
                out.write(chunk)
        result = model_service.predict_video(tmp_path, exercise_hint=exercise)
        return PredictResponse(**result)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/predict/features", response_model=PredictResponse, tags=["Inference"])
def predict_from_features(payload: FeaturePredictRequest) -> PredictResponse:
    if not model_service.models_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")
    try:
        result = model_service.predict_from_features(payload.exercise, payload.features)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
