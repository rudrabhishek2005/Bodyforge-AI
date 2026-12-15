"""End-to-end integration tests for Body Forge FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

BASE_URL = "http://127.0.0.1:8000"


def test_endpoints() -> None:
    # 1. GET /health
    with urllib.request.urlopen(f"{BASE_URL}/health", timeout=10) as r:
        assert r.status == 200
        health = json.loads(r.read())
        assert health["status"] == "ok"
        assert health["models_loaded"] is True
        print("[PASS] GET /health:", health)

    # 2. GET /metrics
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=10) as r:
        assert r.status == 200
        metrics = json.loads(r.read())
        assert "exercise_recognition" in metrics
        assert "form_classification" in metrics
        print("[PASS] GET /metrics | ExRec Acc:", metrics["exercise_recognition"]["test_accuracy"])

    # 2b. GET /docs (Swagger UI)
    with urllib.request.urlopen(f"{BASE_URL}/docs", timeout=10) as r:
        assert r.status == 200
        print("[PASS] GET /docs (Swagger UI): 200 OK")

    # 3. POST /predict/features
    sample_ex = "bodyweight-squat"
    feats = metrics["sample_features"][sample_ex]
    req = urllib.request.Request(
        f"{BASE_URL}/predict/features",
        data=json.dumps({"exercise": sample_ex, "features": feats}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        assert r.status == 200
        pred_f = json.loads(r.read())
        assert pred_f["form_label"] in ("good", "incorrect")
        print("[PASS] POST /predict/features:", pred_f["exercise"], pred_f["form_label"], pred_f["form_confidence"])

    # 4. POST /predict with a real Mendeley .mp4 clip
    clip = next(Path("backend/ml/data/clips/bodyweight-squat").rglob("*.mp4"))
    boundary = "----BodyForgeBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{clip.name}"\r\n'
        f"Content-Type: video/mp4\r\n\r\n"
    ).encode("utf-8") + clip.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req_v = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req_v, timeout=60) as r:
        assert r.status == 200
        pred_v = json.loads(r.read())
        assert pred_v["form_label"] in ("good", "incorrect")
        assert pred_v["usable_frames"] >= 6
        assert "quality_score" in pred_v and pred_v["quality_score"] > 0
        assert len(pred_v["phase_portrait"]) >= 6
        assert len(pred_v["rep_breakdown"]) >= 1
        print(
            "[PASS] POST /predict (real MP4):",
            clip.name,
            "-> ex:", pred_v["exercise"],
            "form:", pred_v["form_label"],
            "MQS:", pred_v["quality_score"],
            "risk:", pred_v["risk_level"],
            "reps:", pred_v["rep_count"],
            "rep_rows:", len(pred_v["rep_breakdown"]),
        )


if __name__ == "__main__":
    test_endpoints()
