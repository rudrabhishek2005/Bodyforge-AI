"""Pure TensorFlow-Lite BlazePose Landmarker wrapper using MediaPipe's pose_landmarker_full.task.

Falls back cleanly when the `mediapipe` wheel cannot be installed, while also using
`mediapipe.tasks.vision.PoseLandmarker` automatically if available.
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _generate_blazepose_anchors() -> np.ndarray:
    """Generate the 2254 SSD anchors for BlazePose 224x224 detector."""
    strides = [8, 16, 32, 32, 32]
    min_scale, max_scale = 0.1484375, 0.75
    n_layers = len(strides)
    anchors = []
    for layer_idx, stride in enumerate(strides):
        feat_h = int(math.ceil(224 / stride))
        feat_w = int(math.ceil(224 / stride))
        # Match SsdAnchorsCalculator scale interpolation
        # Grouped same-stride layers share anchor scales
        s1 = min_scale + (max_scale - min_scale) * layer_idx / max(n_layers - 1, 1)
        s2 = min_scale + (max_scale - min_scale) * (layer_idx + 1) / max(n_layers - 1, 1)
        s_interp = math.sqrt(s1 * s2)
        for y in range(feat_h):
            cy = (y + 0.5) / feat_h
            for x in range(feat_w):
                cx = (x + 0.5) / feat_w
                anchors.append([cx, cy, s1, s1])
                anchors.append([cx, cy, s_interp, s_interp])
    arr = np.asarray(anchors, dtype=np.float32)
    assert arr.shape == (2254, 4), f"Unexpected anchor shape {arr.shape}"
    return arr


class BlazePoseExtractor:
    """Extracts 33 2D landmarks (x,y,z,vis) and 33 3D world landmarks from videos."""

    def __init__(self, task_path: Path) -> None:
        self.task_path = Path(task_path)
        # Use TFLite BlazePose interpreter directly for deterministic, protobuf-independent execution
        self._mp_available = False
        self._anchors = _generate_blazepose_anchors()
        self._det_interp = None
        self._lm_interp = None

    def _ensure_tflite(self) -> None:
        if self._det_interp is not None:
            return
        Interpreter = None
        for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
            try:
                mod = __import__(mod_name, fromlist=["Interpreter"])
                Interpreter = mod.Interpreter
                break
            except ImportError:
                pass
        if Interpreter is None:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter

        with zipfile.ZipFile(self.task_path) as z:
            det_bytes = z.read("pose_detector.tflite")
            lm_bytes = z.read("pose_landmarks_detector.tflite")
        self._det_interp = Interpreter(model_content=det_bytes)
        self._det_interp.allocate_tensors()
        self._lm_interp = Interpreter(model_content=lm_bytes)
        self._lm_interp.allocate_tensors()

    def _detect_roi(self, rgb_pad: np.ndarray) -> tuple[float, float, float, float, float] | None:
        """Run 224x224 pose detector on padded square RGB image -> (cx, cy, size, angle, score)."""
        self._ensure_tflite()
        inp = cv2.resize(rgb_pad, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        inp = (inp / 127.5) - 1.0
        in_idx = self._det_interp.get_input_details()[0]["index"]
        self._det_interp.set_tensor(in_idx, inp[None, ...])
        self._det_interp.invoke()

        outs = self._det_interp.get_output_details()
        # Identity: [1, 2254, 12], Identity_1: [1, 2254, 1]
        raw_boxes = self._det_interp.get_tensor(outs[0]["index"])[0]
        raw_scores = self._det_interp.get_tensor(outs[1]["index"])[0, :, 0]
        if raw_boxes.shape[-1] != 12:
            raw_boxes, raw_scores = raw_scores, raw_boxes
            raw_scores = raw_scores[:, 0]

        scores = _sigmoid(raw_scores)
        best = int(np.argmax(scores))
        score = float(scores[best])
        if score < 0.35:
            return None

        ax, ay, _, _ = self._anchors[best]
        # Keypoints 0 (mid-hip) and 1 (ROI extent/scale) or 2/3
        kp0_x = raw_boxes[best, 4] / 224.0 + ax
        kp0_y = raw_boxes[best, 5] / 224.0 + ay
        kp1_x = raw_boxes[best, 6] / 224.0 + ax
        kp1_y = raw_boxes[best, 7] / 224.0 + ay
        radius = math.hypot(kp1_x - kp0_x, kp1_y - kp0_y)
        size = max(radius * 2.5, 0.4)
        dx, dy = kp1_x - kp0_x, kp1_y - kp0_y
        angle = (math.pi / 2.0) - math.atan2(-dy, dx)
        return float(kp0_x), float(kp0_y), float(size), float(angle), score

    def _run_landmarks_on_frame(self, rgb: np.ndarray, prev_roi=None):
        """Detect pose landmarks on a single RGB frame, returning (lm2d[33,4], world3d[33,3], roi)."""
        h, w = rgb.shape[:2]
        side = max(h, w)
        pad_y = (side - h) // 2
        pad_x = (side - w) // 2
        sq = cv2.copyMakeBorder(rgb, pad_y, side - h - pad_y, pad_x, side - w - pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        roi = prev_roi
        if roi is None:
            # Start with generous full padded square so full body (head-to-ankles) is visible
            roi = (0.5, 0.5, 1.0, 0.0)

        cx, cy, r_size, _angle = roi
        cx_px, cy_px = cx * side, cy * side
        box_px = max(r_size * side, 64.0)

        # Affine crop centered at (cx_px, cy_px) of size box_px -> 256x256
        src_pts = np.float32([
            [cx_px - box_px / 2, cy_px - box_px / 2],
            [cx_px + box_px / 2, cy_px - box_px / 2],
            [cx_px - box_px / 2, cy_px + box_px / 2],
        ])
        dst_pts = np.float32([[0, 0], [256, 0], [0, 256]])
        M = cv2.getAffineTransform(src_pts, dst_pts)
        crop = cv2.warpAffine(sq, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        self._ensure_tflite()
        inp = crop.astype(np.float32) / 255.0
        in_idx = self._lm_interp.get_input_details()[0]["index"]
        self._lm_interp.set_tensor(in_idx, inp[None, ...])
        self._lm_interp.invoke()

        outs = self._lm_interp.get_output_details()
        out_by_shape = {tuple(o["shape"]): self._lm_interp.get_tensor(o["index"]) for o in outs}
        pres = float(_sigmoid(out_by_shape[(1, 1)][0, 0]))
        if pres < 0.30:
            # Retry with full padded square if tracked ROI lost the person
            if prev_roi is not None and r_size < 0.99:
                return self._run_landmarks_on_frame(rgb, prev_roi=None)
            return None, None, None

        raw_lm = out_by_shape[(1, 195)][0].reshape(39, 5)[:33]
        world_3d = out_by_shape[(1, 117)][0].reshape(39, 3)[:33].copy()

        # Map crop [0..256] coordinates back to original [0..1] image coordinates
        lm_sq_x = (cx_px - box_px / 2) + (raw_lm[:, 0] / 256.0) * box_px
        lm_sq_y = (cy_px - box_px / 2) + (raw_lm[:, 1] / 256.0) * box_px
        x_norm = (lm_sq_x - pad_x) / max(w, 1)
        y_norm = (lm_sq_y - pad_y) / max(h, 1)
        z_norm = (raw_lm[:, 2] / 256.0) * (box_px / max(w, 1))
        vis = np.maximum(_sigmoid(raw_lm[:, 3]), 0.0)
        lm2d = np.column_stack([x_norm, y_norm, z_norm, vis]).astype(np.float32)

        # Update tracking ROI with generous 1.75x body span and minimum 0.65 frame size
        valid = vis >= 0.35
        if valid.sum() >= 6:
            xs_sq = lm_sq_x[valid] / side
            ys_sq = lm_sq_y[valid] / side
            new_cx = float(np.clip(0.5 * (xs_sq.min() + xs_sq.max()), 0.25, 0.75))
            new_cy = float(np.clip(0.5 * (ys_sq.min() + ys_sq.max()), 0.25, 0.75))
            new_sz = float(np.clip(max(xs_sq.max() - xs_sq.min(), ys_sq.max() - ys_sq.min()) * 1.75, 0.65, 1.05))
            next_roi = (new_cx, new_cy, new_sz, 0.0)
        else:
            next_roi = None

        return lm2d, world_3d.astype(np.float32), next_roi

    def extract_video(
        self, video_path: Path, sample_ms: int = 100, max_image: int = 720
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Extract pose sequence from a video file."""
        if self._mp_available:
            return self._extract_with_mediapipe(video_path, sample_ms=sample_ms, max_image=max_image)
        return self._extract_with_tflite(video_path, sample_ms=sample_ms, max_image=max_image)

    def _extract_with_mediapipe(
        self, video_path: Path, sample_ms: int, max_image: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        import mediapipe as mp

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.task_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0 or fps > 240:
            fps = 30.0
        times, lm2d_list, w3d_list = [], [], []
        sampled, frame_idx, next_ms, aspect = 0, -1, 0, 1.0
        try:
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as det:
                while cap.grab():
                    frame_idx += 1
                    t_ms = round(frame_idx * 1000 / fps)
                    if t_ms < next_ms:
                        continue
                    next_ms = t_ms + max(1, sample_ms - round(500 / fps))
                    sampled += 1
                    ok, bgr = cap.retrieve()
                    if not ok or bgr is None:
                        continue
                    h, w = bgr.shape[:2]
                    aspect = w / max(h, 1)
                    if max(h, w) > max_image:
                        sc = max_image / max(h, w)
                        bgr = cv2.resize(bgr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
                    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
                    if res.pose_landmarks:
                        lm = np.array([[p.x, p.y, p.z, float(min(p.visibility or 0.0, p.presence or 1.0))] for p in res.pose_landmarks[0]], dtype=np.float32)
                        w3 = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]], dtype=np.float32) if res.pose_world_landmarks else np.full((33, 3), np.nan, dtype=np.float32)
                        times.append(t_ms / 1000.0)
                        lm2d_list.append(lm)
                        w3d_list.append(w3)
        finally:
            cap.release()
        if not times:
            return np.empty(0), np.empty((0, 33, 4), np.float32), np.empty((0, 33, 3), np.float32), float(aspect), sampled
        return np.asarray(times, np.float64), np.stack(lm2d_list), np.stack(w3d_list), float(aspect), sampled

    def _extract_with_tflite(
        self, video_path: Path, sample_ms: int, max_image: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        use_pos_msec = (not np.isfinite(raw_fps)) or raw_fps <= 0 or raw_fps > 240
        fps = 30.0 if use_pos_msec else float(raw_fps)
        raw_nf = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if np.isfinite(raw_nf) and raw_nf > 0 and fps > 0:
            est_dur_ms = (raw_nf / fps) * 1000.0
            # Keep long random YouTube/phone clips fast (~<=300 sampled frames)
            sample_ms = max(sample_ms, int(est_dur_ms / 300))
        times, lm2d_list, w3d_list = [], [], []
        sampled, decoded, frame_idx, next_ms, aspect = 0, 0, -1, 0, 1.0
        prev_roi = None
        try:
            while cap.grab():
                frame_idx += 1
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC) if use_pos_msec else -1.0
                if use_pos_msec and np.isfinite(pos_ms) and pos_ms > 0:
                    t_ms = round(float(pos_ms))
                else:
                    t_ms = round(frame_idx * 1000 / fps)
                if t_ms < next_ms:
                    continue
                next_ms = t_ms + max(1, sample_ms - round(500 / fps))
                sampled += 1
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    if sampled >= 5 and decoded == 0:
                        break
                    continue
                decoded += 1
                h, w = bgr.shape[:2]
                aspect = w / max(h, 1)
                if max(h, w) > max_image:
                    sc = max_image / max(h, w)
                    bgr = cv2.resize(bgr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                lm2d, w3d, prev_roi = self._run_landmarks_on_frame(rgb, prev_roi=prev_roi)
                if lm2d is not None:
                    times.append(t_ms / 1000.0)
                    lm2d_list.append(lm2d)
                    w3d_list.append(w3d)
        finally:
            cap.release()
        if decoded == 0:
            # Fallback to PyAV when OpenCV lacks software codec (e.g. YouTube AV1 / HEVC)
            return self._extract_with_pyav(video_path, sample_ms=sample_ms, max_image=max_image)
        if not times:
            return np.empty(0), np.empty((0, 33, 4), np.float32), np.empty((0, 33, 3), np.float32), float(aspect), sampled
        return np.asarray(times, np.float64), np.stack(lm2d_list), np.stack(w3d_list), float(aspect), sampled

    def _extract_with_pyav(
        self, video_path: Path, sample_ms: int, max_image: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        import av

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        avg_fps = float(stream.average_rate) if stream.average_rate else 30.0
        if not np.isfinite(avg_fps) or avg_fps <= 0 or avg_fps > 240:
            avg_fps = 30.0
        time_base = float(stream.time_base) if stream.time_base else (1.0 / avg_fps)
        if stream.duration:
            est_dur_ms = float(stream.duration) * time_base * 1000.0
            sample_ms = max(sample_ms, int(est_dur_ms / 300))

        rot_raw = str(stream.metadata.get("rotate", "0")).strip()
        rot_deg = int(rot_raw) % 360 if rot_raw.lstrip("-").isdigit() else 0

        times, lm2d_list, w3d_list = [], [], []
        sampled, frame_idx, next_ms, aspect = 0, -1, 0, 1.0
        prev_roi = None
        try:
            for frame in container.decode(stream):
                frame_idx += 1
                if frame.pts is not None:
                    t_ms = round(float(frame.pts) * time_base * 1000.0)
                else:
                    t_ms = round(frame_idx * 1000.0 / avg_fps)
                if t_ms < next_ms:
                    continue
                next_ms = t_ms + max(1, sample_ms - 10)
                sampled += 1
                rgb = frame.to_ndarray(format="rgb24")
                if rot_deg == 90:
                    rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
                elif rot_deg == 180:
                    rgb = cv2.rotate(rgb, cv2.ROTATE_180)
                elif rot_deg == 270:
                    rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
                h, w = rgb.shape[:2]
                aspect = w / max(h, 1)
                if max(h, w) > max_image:
                    sc = max_image / max(h, w)
                    rgb = cv2.resize(rgb, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
                lm2d, w3d, prev_roi = self._run_landmarks_on_frame(rgb, prev_roi=prev_roi)
                if lm2d is not None:
                    times.append(t_ms / 1000.0)
                    lm2d_list.append(lm2d)
                    w3d_list.append(w3d)
        finally:
            container.close()
        if not times:
            return np.empty(0), np.empty((0, 33, 4), np.float32), np.empty((0, 33, 3), np.float32), float(aspect), sampled
        return np.asarray(times, np.float64), np.stack(lm2d_list), np.stack(w3d_list), float(aspect), sampled
