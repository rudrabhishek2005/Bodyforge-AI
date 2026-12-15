"""Pydantic request and response schemas for Body Forge API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    models_loaded: bool
    pose_model_available: bool
    loaded_exercises: list[str]
    device: str


class TimePoint(BaseModel):
    t: float
    angle: float


class ErpPoint(BaseModel):
    t: float
    delta_angle: float
    delta_distance: float


class FeatureAttribution(BaseModel):
    feature: str
    value: float
    importance: float


class PhasePoint(BaseModel):
    t: float
    theta_norm: float
    omega_norm: float


class RepMetric(BaseModel):
    rep_index: int
    start_s: float
    peak_s: float
    end_s: float
    duration_s: float
    eccentric_s: float
    concentric_s: float
    tempo_ratio: float
    rom_deg: float
    peak_flexion_deg: float
    erp_sync: float
    rep_quality: float
    status: str


class PredictResponse(BaseModel):
    exercise: str
    exercise_confidence: float
    exercise_probabilities: dict[str, float]
    form_label: Literal["good", "incorrect"]
    form_confidence: float
    form_probabilities: dict[str, float]
    rep_count: int
    avg_rep_duration_s: float
    rom_deg: float
    rep_timestamps: list[float]
    usable_frames: int
    total_sampled_frames: int
    pose_coverage: float
    quality_score: float = 0.0
    risk_level: str = "Moderate Risk"
    biomech_subscores: dict[str, float] = {}
    asymmetry_pct: float = 0.0
    smoothness_score: float = 0.0
    fatigue_drift_deg: float = 0.0
    angle_series: list[TimePoint]
    erp_series: list[ErpPoint]
    phase_portrait: list[PhasePoint] = []
    rep_breakdown: list[RepMetric] = []
    top_explanations: list[FeatureAttribution]
    feedback: list[str]
    inference_ms: float


class FeaturePredictRequest(BaseModel):
    exercise: Literal["bodyweight-squat", "push-up", "biceps-curl"]
    features: list[float] = Field(..., min_length=10, description="Extracted biomechanical + ERP feature vector")


class MetricsResponse(BaseModel):
    project_title: str
    dataset_summary: dict[str, Any]
    exercise_recognition: dict[str, Any]
    form_classification: dict[str, Any]
    model_comparison: list[dict[str, Any]]
    base_paper_comparison: list[dict[str, Any]]
    explainability: dict[str, Any]
    overfitting_check: dict[str, Any]
    sample_features: dict[str, list[float]] = {}
    ui_prmd_benchmark: dict[str, Any] = {}
    exercise_correction_benchmarks: dict[str, Any] = {}
