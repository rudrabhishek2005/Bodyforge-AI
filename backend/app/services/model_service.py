"""Model loading and inference service (loaded once at FastAPI startup)."""

from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import cv2
import joblib
import numpy as np
import torch

from app.utils.config import settings
from ml.blazepose_tflite import BlazePoseExtractor
from ml.dl_models import BasePaperCNN1D, BiLSTMClassifier, ImprovedCNNBiLSTMAttn, predict_torch_proba
from ml.erp_features import (
    EXERCISES,
    EXERCISE_SIGNALS,
    _joint_angle_nd,
    build_tabular_features,
    build_universal_sequence,
    compute_conference_analytics,
    compute_erp_pair,
    count_repetitions,
    extract_exercise_frame,
    savgol_smooth,
)
from ml.video_transfer import VideoTransferExtractor

DL_CLS_MAP = {
    "BasePaper_1D_CNN": BasePaperCNN1D,
    "BiLSTM": BiLSTMClassifier,
    "Improved_CNN_BiLSTM_Attn": ImprovedCNNBiLSTMAttn,
}


class ModelService:
    """Singleton service holding trained exercise & form classifiers + BlazePose landmarker."""

    def __init__(self) -> None:
        self.models_loaded: bool = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.exercise_bundle: dict[str, Any] | None = None
        self.exercise_dl_bundle: dict[str, Any] | None = None
        self.form_bundles: dict[str, dict[str, Any]] = {}
        self.form_dl_bundles: dict[str, dict[str, Any]] = {}
        self.metrics_report: dict[str, Any] = {}
        self.pose_model_path: Path = settings.pose_model_file
        self.pose_extractor: BlazePoseExtractor | None = None
        self.transfer_extractor: VideoTransferExtractor | None = None

    @staticmethod
    def _resolve_checkpoint_path(ckpt_str: str | None, model_dir: Path) -> Path | None:
        if not ckpt_str:
            return None
        p = Path(ckpt_str)
        if p.exists():
            return p
        # Handle Windows/Posix absolute paths recorded during training when deploying on Linux (e.g. Render)
        name = PureWindowsPath(ckpt_str).name if "\\" in ckpt_str else PurePosixPath(ckpt_str).name
        candidate = model_dir / "checkpoints" / name
        return candidate if candidate.exists() else None

    def load(self) -> None:
        model_dir = settings.model_dir_path
        ex_path = model_dir / "exercise_classifier.joblib"
        form_path = model_dir / "form_classifiers.joblib"
        metrics_path = model_dir / "metrics_report.json"

        self.exercise_dl_bundle = None
        if ex_path.exists():
            self.exercise_bundle = joblib.load(ex_path)
            ckpt_p = self._resolve_checkpoint_path(self.exercise_bundle.get("dl_checkpoint"), model_dir)
            cls_name = self.exercise_bundle.get("dl_cls_name", "Improved_CNN_BiLSTM_Attn")
            if self.exercise_bundle.get("use_dl") and ckpt_p is not None and cls_name in DL_CLS_MAP:
                ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                mdl = DL_CLS_MAP[cls_name](ckpt["in_channels"], ckpt["num_classes"]).to(self.device)
                mdl.load_state_dict(ckpt["state_dict"])
                mdl.eval()
                self.exercise_dl_bundle = {
                    "model": mdl,
                    "mean": ckpt["mean"],
                    "std": ckpt["std"],
                    "device": self.device,
                }
        if form_path.exists():
            self.form_bundles = joblib.load(form_path)
            self.form_dl_bundles = {}
            for ex, b in self.form_bundles.items():
                ck_p = self._resolve_checkpoint_path(b.get("dl_expert_checkpoint"), model_dir)
                cls_nm = b.get("dl_expert_cls", "Improved_CNN_BiLSTM_Attn")
                if ck_p is not None and cls_nm in DL_CLS_MAP:
                    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                    mdl_f = DL_CLS_MAP[cls_nm](ck["in_channels"], ck["num_classes"]).to(self.device)
                    mdl_f.load_state_dict(ck["state_dict"])
                    mdl_f.eval()
                    self.form_dl_bundles[ex] = {
                        "model": mdl_f, "mean": ck["mean"], "std": ck["std"], "device": self.device,
                    }
        if metrics_path.exists():
            self.metrics_report = json.loads(metrics_path.read_text(encoding="utf-8"))
        if self.pose_model_path.exists():
            self.pose_extractor = BlazePoseExtractor(self.pose_model_path)

        self.models_loaded = bool(self.exercise_bundle and len(self.form_bundles) == len(EXERCISES))

    def _extract_video_landmarks(
        self, video_path: Path, sample_ms: int = 100, max_image: int = 720
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Extract 2D and 3D BlazePose landmarks from an uploaded video."""
        if self.pose_extractor is None:
            if not self.pose_model_path.exists():
                raise FileNotFoundError(f"Pose landmarker missing at {self.pose_model_path}")
            self.pose_extractor = BlazePoseExtractor(self.pose_model_path)

        times, lm2d, w3d, aspect, sampled = self.pose_extractor.extract_video(
            video_path, sample_ms=sample_ms, max_image=max_image
        )
        if len(times) < 6:
            raise ValueError(
                f"Insufficient human pose frames detected ({len(times)}/{sampled}). "
                "Ensure full body is clearly visible in the video."
            )
        return times, lm2d, w3d, aspect, sampled

    @staticmethod
    def _universal_sequence_to_tabular(seq: np.ndarray) -> np.ndarray:
        """Summarize (seq_len, 18) universal + ERP sequence into fixed tabular features."""
        feats = []
        for c in range(seq.shape[1]):
            col = seq[:, c]
            q10, q50, q90 = np.percentile(col, [10, 50, 90])
            d = np.diff(col)
            feats.extend([
                float(q10), float(q50), float(q90), float(q90 - q10),
                float(np.mean(col)), float(np.std(col)),
                float(np.mean(np.abs(d))), float(np.max(np.abs(d))),
            ])
        return np.asarray(feats, dtype=np.float32)

    def _predict_exercise(self, univ_seq: np.ndarray) -> tuple[str, float, dict[str, float]]:
        assert self.exercise_bundle is not None
        classes = list(self.exercise_bundle["classes"])
        if self.exercise_dl_bundle is not None:
            probs = predict_torch_proba(self.exercise_dl_bundle, univ_seq[np.newaxis, :, :])[0]
        else:
            pipe = self.exercise_bundle["pipeline"]
            x_tab = self._universal_sequence_to_tabular(univ_seq).reshape(1, -1)
            probs = pipe.predict_proba(x_tab)[0]
        best_idx = int(np.argmax(probs))
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        return classes[best_idx], round(float(probs[best_idx]), 4), prob_map

    def _assess_biomech_and_blend(
        self,
        exercise: str,
        ex_arr: np.ndarray,
        ex_t: np.ndarray,
        rep_info: dict[str, Any],
        da: np.ndarray,
        dd: np.ndarray,
        p_ml_bad: float,
        feat_vec: np.ndarray | None = None,
        is_lateral_view: bool = False,
    ) -> tuple[float, list[str], float]:
        """Compute view-invariant biomechanical faults, check domain OOD, and fuse with ML score."""
        pre_conf = compute_conference_analytics(ex_t, ex_arr, da, dd, rep_info, exercise, 1.0 - p_ml_bad)
        sub = pre_conf["biomech_subscores"]
        rom = float(rep_info["rom_deg"])
        asym = float(pre_conf["asymmetry_pct"])
        if is_lateral_view and exercise in ("push-up", "bodyweight-squat"):
            asym = min(asym, 15.0)
        sym = max(0.0, 100.0 - asym)
        erp = float(sub["erp_coordination"])
        smooth = float(sub["smoothness_index"])
        reps = int(rep_info["rep_count"])

        min_rom = {"bodyweight-squat": 48.0, "push-up": 42.0, "biceps-curl": 48.0}.get(exercise, 45.0)
        target_rom = {"bodyweight-squat": 85.0, "push-up": 65.0, "biceps-curl": 75.0}.get(exercise, 75.0)

        faults: list[str] = []
        if reps == 0 or rom < min_rom:
            faults.append(f"Limited range of motion ({rom:.0f}°; aim for at least {min_rom:.0f}°)")
        if erp < 42.0:
            faults.append(f"Low inter-joint ERP coordination ({erp:.0f}/100)")
        if exercise == "bodyweight-squat":
            if asym > 32.0:
                faults.append(f"High left/right squat asymmetry ({asym:.1f}%)")
            torso_p90 = float(np.nanpercentile(ex_arr[:, 3], 90) * 180.0) if np.isfinite(ex_arr[:, 3]).any() else 0.0
            if torso_p90 > 42.0:
                faults.append(f"Excessive forward torso lean ({torso_p90:.0f}°)")
            valgus_p10 = float(np.nanpercentile(ex_arr[:, 8], 10)) if np.isfinite(ex_arr[:, 8]).any() else 1.0
            if valgus_p10 < 0.72:
                faults.append(f"Knee valgus inward collapse detected (ratio {valgus_p10:.2f})")
            kt_p90 = float(np.nanpercentile(ex_arr[:, 5], 90)) if np.isfinite(ex_arr[:, 5]).any() else 0.0
            if kt_p90 > 0.38:
                faults.append("Excessive forward knee-over-toe travel")
        elif exercise == "push-up":
            off_med = float(np.nanmedian(ex_arr[:, 3])) if np.isfinite(ex_arr[:, 3]).any() else 0.0
            if off_med > 0.185:
                faults.append(f"Hip sag or pike alignment break (offset {off_med:.2f})")
            flare_med = float(np.nanmedian(ex_arr[:, 8])) if np.isfinite(ex_arr[:, 8]).any() else 1.0
            if flare_med > 1.85:
                faults.append(f"Wide elbow flare during push-up (ratio {flare_med:.2f})")
        elif exercise == "biceps-curl":
            sway_p90 = float(np.nanpercentile(ex_arr[:, 11], 90) * 180.0) if np.isfinite(ex_arr[:, 11]).any() else 0.0
            if sway_p90 > 16.0:
                faults.append(f"Excessive torso swing during curl ({sway_p90:.0f}°)")
            ua = np.nanmax(ex_arr[:, [5, 6]], axis=1)
            if np.isfinite(ua).any():
                ua_p90 = float(np.nanpercentile(ua, 90) * 180.0)
                if ua_p90 > 41.0:
                    faults.append(f"Upper-arm elbow drift forward ({ua_p90:.0f}°)")

        rom_s = min(1.0, rom / target_rom)
        bio_good = float(
            np.clip(
                0.42 * rom_s + 0.28 * (erp / 100.0) + 0.18 * (sym / 100.0) + 0.12 * (smooth / 100.0) - 0.24 * len(faults),
                0.0,
                1.0,
            )
        )
        bio_bad = 1.0 - bio_good

        is_ood = False
        if feat_vec is not None and exercise in self.form_bundles:
            pipe = self.form_bundles[exercise].get("expert_pipelines", {}).get("Pose_LogisticRegression")
            if pipe is not None and "sel" in pipe.named_steps:
                xt = pipe.named_steps["sel"].transform(
                    pipe.named_steps["scaler"].transform(
                        pipe.named_steps["var"].transform(
                            pipe.named_steps["imp"].transform(feat_vec.reshape(1, -1))
                        )
                    )
                )[0]
                ax = np.abs(xt)
                is_ood = float(np.percentile(ax, 90)) > 1.50 or float(np.max(ax)) > 2.60

        if len(faults) >= 2:
            p_final_bad = float(max(0.78, bio_bad))
        elif len(faults) == 1:
            p_final_bad = float(np.clip(0.35 * p_ml_bad + 0.65 * max(0.60, bio_bad), 0.56, 0.95))
        elif is_ood:
            p_final_bad = float(np.clip(0.28 * p_ml_bad + 0.72 * bio_bad, 0.02, 0.98))
        else:
            p_final_bad = float(np.clip(0.72 * p_ml_bad + 0.28 * bio_bad, 0.02, 0.98))

        return p_final_bad, faults, asym

    def _generate_feedback(
        self,
        exercise: str,
        form_label: str,
        rep_info: dict[str, Any],
        top_attrs: list[dict[str, Any]],
        bio_faults: list[str] | None = None,
    ) -> list[str]:
        tips: list[str] = []
        if form_label == "good":
            tips.append(f"Good {exercise.replace('-', ' ')} mechanics detected with stable joint coordination.")
        else:
            tips.append(f"Form deviations detected during {exercise.replace('-', ' ')}; review highlighted joint signals.")
        if bio_faults:
            for fault in bio_faults:
                tips.append(f"Biomechanical alert: {fault}.")
        if rep_info["rep_count"] == 0:
            tips.append("No full repetition cycle detected; try capturing at least 1-2 complete reps.")
        else:
            tips.append(
                f"Detected {rep_info['rep_count']} repetition(s) with {rep_info['rom_deg']}° primary range of motion."
            )
        if top_attrs:
            top_names = ", ".join(a["feature"].replace("_", " ") for a in top_attrs[:2])
            tips.append(f"Key biomechanical drivers: {top_names}.")
        return tips

    def predict_video(self, video_path: Path, exercise_hint: str | None = None) -> dict[str, Any]:
        if not self.models_loaded:
            raise RuntimeError("Trained models are not loaded. Run backend/ml/train.py first.")

        t0 = time.perf_counter()
        t, lm2d, w3d, aspect, sampled = self._extract_video_landmarks(video_path)
        full_univ, univ_seq = build_universal_sequence(t, lm2d, aspect=aspect, world_3d=w3d, seq_len=96)
        if len(full_univ) < 6:
            raise ValueError("Pose sequence too short after filtering.")

        if exercise_hint and exercise_hint in EXERCISES:
            detected_ex = exercise_hint
            ex_conf = 1.0
            ex_probs = {ex: (1.0 if ex == exercise_hint else 0.0) for ex in EXERCISES}
        else:
            detected_ex, ex_conf, ex_probs = self._predict_exercise(univ_seq)

        # Extract exercise-specific frame trajectories + 2D sagittal fallback for lateral views
        ex_rows, ex_times, side_e2 = [], [], []
        for i in range(len(lm2d)):
            vec = extract_exercise_frame(lm2d[i], aspect=aspect, exercise=detected_ex, world_3d=w3d[i])
            if vec is not None:
                ex_rows.append(vec)
                ex_times.append(t[i])
                if detected_ex == "bodyweight-squat":
                    vl = float(np.mean(lm2d[i, [23, 25, 27], 3]))
                    vr = float(np.mean(lm2d[i, [24, 26, 28], 3]))
                    ids = [23, 25, 27] if vl >= vr else [24, 26, 28]
                else:
                    vl = float(np.mean(lm2d[i, [11, 13, 15], 3]))
                    vr = float(np.mean(lm2d[i, [12, 14, 16], 3]))
                    ids = [11, 13, 15] if vl >= vr else [12, 14, 16]
                a2 = lm2d[i, ids[0], :2] * np.array([aspect, 1.0])
                b2 = lm2d[i, ids[1], :2] * np.array([aspect, 1.0])
                c2 = lm2d[i, ids[2], :2] * np.array([aspect, 1.0])
                side_e2.append(_joint_angle_nd(a2, b2, c2))
        if len(ex_rows) < 6:
            raise ValueError(f"Too few valid pose frames for {detected_ex} ({len(ex_rows)} frames).")

        ex_arr = np.vstack(ex_rows)
        ex_t = np.asarray(ex_times, dtype=np.float64)
        e2_arr = np.asarray(side_e2, dtype=np.float64)
        sh_dx = float(np.median(np.abs(lm2d[:, 11, 0] - lm2d[:, 12, 0]) * aspect))
        is_lateral_view = sh_dx < 0.16
        feat_vec, feat_names = build_tabular_features(
            ex_t, ex_arr, univ_seq, detected_ex, landmarks_2d=lm2d, world_3d=w3d
        )

        bundle = self.form_bundles[detected_ex]
        expert_pipes = bundle.get("expert_pipelines", {})
        pose_experts = bundle.get("pose_experts", [])
        if pose_experts and expert_pipes and detected_ex in self.form_dl_bundles:
            p_pose = np.mean([expert_pipes[en].predict_proba(feat_vec.reshape(1, -1))[0] for en in pose_experts], axis=0)

            # Build (96, C) sequence tensor matching data_pipeline.py
            idx_seq = np.arange(len(ex_arr))
            clean_arr = ex_arr.astype(np.float64).copy()
            for c_i in range(clean_arr.shape[1]):
                ok_c = np.isfinite(clean_arr[:, c_i])
                if ok_c.sum() >= 2:
                    clean_arr[:, c_i] = savgol_smooth(np.interp(idx_seq, idx_seq[ok_c], clean_arr[ok_c, c_i]))
                elif ok_c.sum() == 1:
                    clean_arr[:, c_i] = clean_arr[ok_c, c_i][0]
                else:
                    clean_arr[:, c_i] = 0.0
            if detected_ex == "bodyweight-squat":
                p1a, p1d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 0], ex_t)
                p2a, p2d = compute_erp_pair(clean_arr[:, 0], clean_arr[:, 2], ex_t)
            elif detected_ex == "push-up":
                p1a, p1d = compute_erp_pair(clean_arr[:, 2], clean_arr[:, 0], ex_t)
                p2a, p2d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 0], ex_t)
            else:
                p1a, p1d = compute_erp_pair(clean_arr[:, 0], clean_arr[:, 5], ex_t)
                p2a, p2d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 6], ex_t)
            seq_raw = np.column_stack([clean_arr, p1a, p1d, p2a, p2d])
            g_src = np.linspace(0.0, 1.0, len(seq_raw))
            g_dst = np.linspace(0.0, 1.0, 96)
            ex_seq = np.column_stack([np.interp(g_dst, g_src, seq_raw[:, c_i]) for c_i in range(seq_raw.shape[1])]).astype(np.float32)
            p_dl = predict_torch_proba(self.form_dl_bundles[detected_ex], ex_seq[np.newaxis, :, :])[0]

            w = bundle.get("weights", {"pose": 0.58, "dl": 0.32, "swin": 0.10})
            use_swin = (not settings.DISABLE_VIDEO_TRANSFER) and ("Transfer_Swin3D_T" in expert_pipes)
            if use_swin:
                if self.transfer_extractor is None:
                    self.transfer_extractor = VideoTransferExtractor(self.device, lazy=True)
                swin_feat = self.transfer_extractor.extract_swin_only(video_path, lm2d)
                p_swin = expert_pipes["Transfer_Swin3D_T"].predict_proba(swin_feat.reshape(1, -1))[0]
                # Keep pose+ERP dominant (90%) so unseen webcam/room backgrounds do not trigger false negatives
                probs = 0.58 * p_pose + 0.32 * p_dl + 0.10 * p_swin
            else:
                wp, wd = float(w.get("pose", 0.58)), float(w.get("dl", 0.32))
                denom = max(wp + wd, 1e-6)
                probs = (wp / denom) * p_pose + (wd / denom) * p_dl
        else:
            probs = bundle["pipeline"].predict_proba(feat_vec.reshape(1, -1))[0]
        primary_idx = 2 if detected_ex == "biceps-curl" else 0
        rep_info = count_repetitions(ex_t, ex_arr[:, primary_idx], detected_ex)
        rep_info_2d = count_repetitions(ex_t, e2_arr, detected_ex)
        if is_lateral_view and rep_info_2d["rom_deg"] > rep_info["rom_deg"] * 1.35 and rep_info_2d["rom_deg"] >= 40.0:
            rep_info = rep_info_2d
        if rep_info["rep_count"] == 0 and rep_info["rom_deg"] >= 50.0:
            rep_info["rep_count"] = 1

        # ERP series for plotting
        if detected_ex == "bodyweight-squat":
            da, dd = compute_erp_pair(ex_arr[:, 1], ex_arr[:, 0], ex_t)
        elif detected_ex == "push-up":
            da, dd = compute_erp_pair(ex_arr[:, 2], ex_arr[:, 0], ex_t)
        else:
            da, dd = compute_erp_pair(ex_arr[:, 0], ex_arr[:, 5], ex_t)

        # Fuse ML probability with view-invariant biomechanical assessment
        raw_p_bad = float(probs[1])
        p_bad_final, bio_faults, adj_asym = self._assess_biomech_and_blend(
            detected_ex, ex_arr, ex_t, rep_info, da, dd, raw_p_bad, feat_vec=feat_vec, is_lateral_view=is_lateral_view
        )
        p_good_final = 1.0 - p_bad_final

        pred_idx = 1 if p_bad_final >= 0.5 else 0
        form_label = "good" if pred_idx == 0 else "incorrect"
        form_conf = round(p_good_final if pred_idx == 0 else p_bad_final, 4)
        form_probs = {"good": round(p_good_final, 4), "incorrect": round(p_bad_final, 4)}

        erp_series = [
            {"t": round(float(ti), 2), "delta_angle": round(float(a), 3), "delta_distance": round(float(d), 3)}
            for ti, a, d in zip(ex_t, da, dd)
        ]

        conf_stats = compute_conference_analytics(
            ex_t, ex_arr, da, dd, rep_info, detected_ex, p_good_final
        )
        if is_lateral_view and detected_ex in ("push-up", "bodyweight-squat"):
            conf_stats["asymmetry_pct"] = round(adj_asym, 1)
            conf_stats["biomech_subscores"]["symmetry_index"] = round(max(0.0, 100.0 - adj_asym), 1)

        # Top feature attributions from saved model importances
        importances = bundle.get("feature_importances", [])
        top_attrs = []
        for idx in np.argsort(importances)[::-1][:6] if len(importances) == len(feat_vec) else []:
            val = float(feat_vec[idx]) if np.isfinite(feat_vec[idx]) else 0.0
            top_attrs.append({
                "feature": feat_names[idx],
                "value": round(val, 4),
                "importance": round(float(importances[idx]), 4),
            })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "exercise": detected_ex,
            "exercise_confidence": ex_conf,
            "exercise_probabilities": ex_probs,
            "form_label": form_label,
            "form_confidence": form_conf,
            "form_probabilities": form_probs,
            "rep_count": rep_info["rep_count"],
            "avg_rep_duration_s": rep_info["avg_rep_duration_s"],
            "rom_deg": rep_info["rom_deg"],
            "rep_timestamps": rep_info["rep_timestamps"],
            "usable_frames": len(ex_rows),
            "total_sampled_frames": sampled,
            "pose_coverage": round(len(ex_rows) / max(sampled, 1), 4),
            "quality_score": conf_stats["quality_score"],
            "risk_level": conf_stats["risk_level"],
            "biomech_subscores": conf_stats["biomech_subscores"],
            "asymmetry_pct": conf_stats["asymmetry_pct"],
            "smoothness_score": conf_stats["smoothness_score"],
            "fatigue_drift_deg": conf_stats["fatigue_drift_deg"],
            "angle_series": rep_info["angle_series"],
            "erp_series": erp_series,
            "phase_portrait": conf_stats["phase_portrait"],
            "rep_breakdown": conf_stats["rep_breakdown"],
            "top_explanations": top_attrs,
            "feedback": self._generate_feedback(detected_ex, form_label, rep_info, top_attrs, bio_faults),
            "inference_ms": elapsed_ms,
        }

    def predict_from_features(self, exercise: str, features: list[float]) -> dict[str, Any]:
        if not self.models_loaded:
            raise RuntimeError("Trained models are not loaded. Run backend/ml/train.py first.")
        if exercise not in self.form_bundles:
            raise ValueError(f"Unsupported exercise: {exercise}")

        t0 = time.perf_counter()
        bundle = self.form_bundles[exercise]
        expected_dim = bundle["n_features"]
        arr = np.asarray(features, dtype=np.float32)
        if len(arr) != expected_dim:
            raise ValueError(f"Expected {expected_dim} features for {exercise}, received {len(arr)}.")

        pipe = bundle["pipeline"]
        probs = pipe.predict_proba(arr.reshape(1, -1))[0]
        thr = float(bundle.get("threshold", 0.50))
        pred_idx = 1 if float(probs[1]) >= thr else 0
        form_label = "good" if pred_idx == 0 else "incorrect"

        importances = bundle.get("feature_importances", [])
        feat_names = bundle.get("feature_names", [f"f_{i}" for i in range(expected_dim)])
        top_attrs = []
        for idx in np.argsort(importances)[::-1][:6] if len(importances) == expected_dim else []:
            val = float(arr[idx]) if np.isfinite(arr[idx]) else 0.0
            top_attrs.append({
                "feature": feat_names[idx],
                "value": round(val, 4),
                "importance": round(float(importances[idx]), 4),
            })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "exercise": exercise,
            "exercise_confidence": 1.0,
            "exercise_probabilities": {ex: (1.0 if ex == exercise else 0.0) for ex in EXERCISES},
            "form_label": form_label,
            "form_confidence": round(float(probs[pred_idx]), 4),
            "form_probabilities": {"good": round(float(probs[0]), 4), "incorrect": round(float(probs[1]), 4)},
            "rep_count": 0,
            "avg_rep_duration_s": 0.0,
            "rom_deg": 0.0,
            "rep_timestamps": [],
            "usable_frames": 1,
            "total_sampled_frames": 1,
            "pose_coverage": 1.0,
            "angle_series": [],
            "erp_series": [],
            "top_explanations": top_attrs,
            "feedback": [f"Feature-vector classification completed for {exercise}: {form_label} form."],
            "inference_ms": elapsed_ms,
        }


model_service = ModelService()
