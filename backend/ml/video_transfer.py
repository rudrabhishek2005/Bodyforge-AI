"""Shared pretrained video & image transfer-learning feature extractors for Body Forge."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as IM
import torchvision.models.video as VM


def person_bbox_from_landmarks(lm2d: np.ndarray) -> tuple[float, float, float, float]:
    """Compute clip-wide stable person crop box (x1, y1, x2, y2) in [0, 1] from (T, 33, 4)."""
    vis = lm2d[:, :, 3] >= 0.35
    xs = lm2d[:, :, 0][vis]
    ys = lm2d[:, :, 1][vis]
    if len(xs) < 10:
        return 0.05, 0.05, 0.95, 0.95
    x1, x2 = float(np.percentile(xs, 2)), float(np.percentile(xs, 98))
    y1, y2 = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(0.5 * (x2 - x1), 0.5 * (y2 - y1)) * 1.28
    half = max(half, 0.22)
    return max(0.0, cx - half), max(0.0, cy - half), min(1.0, cx + half), min(1.0, cy + half)


class VideoTransferExtractor:
    """Extracts R3D-18, MobileNetV3, person-cropped R(2+1)D-18, ResNet34, Motion-Diff R3D, and Swin3D-T."""

    def __init__(self, device: torch.device | None = None, lazy: bool = True) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._r3d = None
        self._mnet = None
        self._r2p1 = None
        self._res34 = None
        self._swin = None

        self.mean_v = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        self.std_v = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)
        self.mean_i = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std_i = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.mean_sw = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1, 1)
        self.std_sw = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1, 1)

        if not lazy:
            _ = (self.r3d, self.mnet, self.r2p1, self.res34, self.swin)

    @property
    def r3d(self):
        if self._r3d is None:
            m = VM.r3d_18(weights=VM.R3D_18_Weights.DEFAULT)
            m.fc = torch.nn.Identity()
            self._r3d = m.to(self.device).eval()
        return self._r3d

    @property
    def mnet(self):
        if self._mnet is None:
            m = IM.mobilenet_v3_small(weights=IM.MobileNet_V3_Small_Weights.DEFAULT)
            m.classifier = torch.nn.Identity()
            self._mnet = m.to(self.device).eval()
        return self._mnet

    @property
    def r2p1(self):
        if self._r2p1 is None:
            m = VM.r2plus1d_18(weights=VM.R2Plus1D_18_Weights.DEFAULT)
            m.fc = torch.nn.Identity()
            self._r2p1 = m.to(self.device).eval()
        return self._r2p1

    @property
    def res34(self):
        if self._res34 is None:
            m = IM.resnet34(weights=IM.ResNet34_Weights.DEFAULT)
            m.fc = torch.nn.Identity()
            self._res34 = m.to(self.device).eval()
        return self._res34

    @property
    def swin(self):
        if self._swin is None:
            m = VM.swin3d_t(weights=VM.Swin3D_T_Weights.KINETICS400_V1)
            m.head = torch.nn.Identity()
            self._swin = m.to(self.device).eval()
        return self._swin

    def extract_swin_only(self, video_path: Path, lm2d: np.ndarray) -> np.ndarray:
        """Lightweight single-backbone Swin3D-T feature extraction (1536 dims) for production inference."""
        x1n, y1n, x2n, y2n = person_bbox_from_landmarks(lm2d)
        cap = cv2.VideoCapture(str(video_path))
        raw_nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if raw_nf > 0:
            target_idxs = set(np.linspace(0, raw_nf - 1, 32).round().astype(int).tolist())
            max_ix = max(target_idxs)
        else:
            # Handle WebM / live camera streams without a frame-count header
            target_idxs = None
            max_ix = 900

        crop_rgb = []
        fi = -1
        while cap.grab():
            fi += 1
            if target_idxs is None or fi in target_idxs:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    h, w = bgr.shape[:2]
                    px1, py1 = max(0, int(x1n * w)), max(0, int(y1n * h))
                    px2, py2 = min(w, max(px1 + 16, int(x2n * w))), min(h, max(py1 + 16, int(y2n * h)))
                    c = bgr[py1:py2, px1:px2]
                    ch, cw = c.shape[:2]
                    sd = max(ch, cw)
                    sq = cv2.copyMakeBorder(
                        c, (sd - ch) // 2, sd - ch - (sd - ch) // 2,
                        (sd - cw) // 2, sd - cw - (sd - cw) // 2, cv2.BORDER_CONSTANT,
                    )
                    crop_rgb.append(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB), (224, 224)))
            if fi >= max_ix:
                break
        cap.release()

        if len(crop_rgb) == 0:
            try:
                import av

                container = av.open(str(video_path))
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                total = int(stream.frames or 0)
                step = max(1, total // 32) if total > 32 else 1
                for idx, frame in enumerate(container.decode(stream)):
                    if idx % step != 0:
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
                    h, w = rgb.shape[:2]
                    px1, py1 = max(0, int(x1n * w)), max(0, int(y1n * h))
                    px2, py2 = min(w, max(px1 + 16, int(x2n * w))), min(h, max(py1 + 16, int(y2n * h)))
                    c = rgb[py1:py2, px1:px2]
                    ch, cw = c.shape[:2]
                    sd = max(ch, cw)
                    sq = cv2.copyMakeBorder(
                        c, (sd - ch) // 2, sd - ch - (sd - ch) // 2,
                        (sd - cw) // 2, sd - cw - (sd - cw) // 2, cv2.BORDER_CONSTANT,
                    )
                    crop_rgb.append(cv2.resize(sq, (224, 224)))
                    if len(crop_rgb) >= 64:
                        break
                container.close()
            except Exception:
                pass

        if len(crop_rgb) > 32:
            pick = np.linspace(0, len(crop_rgb) - 1, 32).round().astype(int)
            crop_rgb = [crop_rgb[i] for i in pick]
        while len(crop_rgb) < 32:
            crop_rgb.append(crop_rgb[-1] if crop_rgb else np.zeros((224, 224, 3), dtype=np.uint8))

        arr_c = np.stack(crop_rgb[:32]).astype(np.float32) / 255.0
        with torch.no_grad():
            tsw = torch.from_numpy(arr_c).to(self.device).permute(3, 0, 1, 2)  # (3, 32, 224, 224)
            csw = (torch.stack([tsw[:, 0:16], tsw[:, 16:32]]) - self.mean_sw) / self.std_sw
            esw = self.swin(csw)
            return torch.cat([esw.mean(0), esw.std(0)]).cpu().numpy().astype(np.float32)

    def extract_all(self, video_path: Path, lm2d: np.ndarray) -> dict[str, np.ndarray]:
        """Return modality dict: R3D_MNet (2176), Crop_R2P1_Res34 (2048), Motion_R3D (1024), Swin3D_T (1536)."""
        x1n, y1n, x2n, y2n = person_bbox_from_landmarks(lm2d)
        cap = cv2.VideoCapture(str(video_path))
        raw_nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        nf = raw_nf if raw_nf > 0 else 180
        target_idxs = set(np.linspace(0, max(nf - 1, 0), 49).round().astype(int).tolist())
        max_ix = max(target_idxs) if target_idxs else 0

        full_rgb, crop_rgb, crop_gray = [], [], []
        fi = -1
        while cap.grab():
            fi += 1
            if fi in target_idxs:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    h, w = bgr.shape[:2]
                    full_rgb.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (160, 160)))
                    px1, py1 = max(0, int(x1n * w)), max(0, int(y1n * h))
                    px2, py2 = min(w, max(px1 + 16, int(x2n * w))), min(h, max(py1 + 16, int(y2n * h)))
                    c = bgr[py1:py2, px1:px2]
                    ch, cw = c.shape[:2]
                    sd = max(ch, cw)
                    sq = cv2.copyMakeBorder(c, (sd - ch) // 2, sd - ch - (sd - ch) // 2, (sd - cw) // 2, sd - cw - (sd - cw) // 2, cv2.BORDER_CONSTANT)
                    sq_rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
                    crop_rgb.append(cv2.resize(sq_rgb, (224, 224)))
                    crop_gray.append(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), (112, 112)).astype(np.float32) / 255.0)
            if fi >= max_ix:
                break
        cap.release()

        for lst, shape in ((full_rgb, (160, 160, 3)), (crop_rgb, (224, 224, 3)), (crop_gray, (112, 112))):
            while len(lst) < 49:
                lst.append(lst[-1] if lst else np.zeros(shape, dtype=np.float32 if len(shape) == 2 else np.uint8))

        arr_f = np.stack(full_rgb[:48]).astype(np.float32) / 255.0
        arr_c = np.stack(crop_rgb[:48]).astype(np.float32) / 255.0
        arr_g = np.stack(crop_gray[:49])

        d1 = np.abs(arr_g[1:] - arr_g[:-1])
        d2 = np.abs(np.roll(arr_g, -2, axis=0)[:-1] - arr_g[:-1])
        mot = np.stack([np.clip(d1 * 3.5, 0.0, 1.0), np.clip(d2 * 3.0, 0.0, 1.0), np.clip(0.5 + 2.0 * (arr_g[1:] - arr_g[:-1]), 0.0, 1.0)], axis=1)

        with torch.no_grad():
            # 1. Full R3D-18 + MobileNetV3
            tf = torch.from_numpy(arr_f).to(self.device).permute(0, 3, 1, 2)
            tf112 = torch.nn.functional.interpolate(tf, size=(112, 112), mode="bilinear", align_corners=False)
            cf = (torch.stack([tf112[0:16].permute(1, 0, 2, 3), tf112[16:32].permute(1, 0, 2, 3), tf112[32:48].permute(1, 0, 2, 3)]) - self.mean_v) / self.std_v
            er3d = self.r3d(cf)
            tf224 = (torch.nn.functional.interpolate(tf[::4], size=(224, 224), mode="bilinear", align_corners=False) - self.mean_i) / self.std_i
            emn = self.mnet(tf224)
            v_full = torch.cat([er3d.mean(0), er3d.std(0), emn.mean(0), emn.std(0)]).cpu().numpy().astype(np.float32)

            # 2. Cropped R(2+1)D-18 + ResNet34
            tc = torch.from_numpy(arr_c).to(self.device).permute(0, 3, 1, 2)
            tc112 = torch.nn.functional.interpolate(tc, size=(112, 112), mode="bilinear", align_corners=False)
            cc = (torch.stack([tc112[0:16].permute(1, 0, 2, 3), tc112[16:32].permute(1, 0, 2, 3), tc112[32:48].permute(1, 0, 2, 3)]) - self.mean_v) / self.std_v
            er2p1 = self.r2p1(cc)
            tc224 = (tc[::4] - self.mean_i) / self.std_i
            eres = self.res34(tc224)
            v_crop = torch.cat([er2p1.mean(0), er2p1.std(0), eres.mean(0), eres.std(0)]).cpu().numpy().astype(np.float32)

            # 3. Motion-Diff R3D-18
            tm = torch.from_numpy(mot).to(self.device)
            cm = (torch.stack([tm[0:16].permute(1, 0, 2, 3), tm[16:32].permute(1, 0, 2, 3), tm[32:48].permute(1, 0, 2, 3)]) - self.mean_v) / self.std_v
            emot = self.r3d(cm)
            v_mot = torch.cat([emot.mean(0), emot.std(0)]).cpu().numpy().astype(np.float32)

            # 4. Swin3D-T (32 frames from 48)
            sw_idx = np.linspace(0, 47, 32).round().astype(int)
            tsw = tc[sw_idx].permute(1, 0, 2, 3)  # (3, 32, 224, 224)
            csw = (torch.stack([tsw[:, 0:16], tsw[:, 16:32]]) - self.mean_sw) / self.std_sw
            esw = self.swin(csw)
            v_swin = torch.cat([esw.mean(0), esw.std(0)]).cpu().numpy().astype(np.float32)

        return {
            "R3D_MNet": v_full,
            "Crop_R2P1_Res34": v_crop,
            "Motion_R3D": v_mot,
            "Swin3D_T": v_swin,
        }
