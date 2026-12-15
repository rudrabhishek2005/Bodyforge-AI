"""Extract person-cropped (pose-guided ROI) R(2+1)D-18 and ResNet34 transfer-learning features."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models as IM
import torchvision.models.video as VM

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _person_bbox_from_pose(pose_npz: Path) -> tuple[float, float, float, float]:
    """Compute clip-wide stable person crop box (x1, y1, x2, y2) in [0, 1] from cached landmarks."""
    with np.load(pose_npz, allow_pickle=False) as z:
        lm2d = z["lm2d"]  # (T, 33, 4)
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
    return (
        max(0.0, cx - half),
        max(0.0, cy - half),
        min(1.0, cx + half),
        min(1.0, cy + half),
    )


def extract_cropped_transfer(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in df.iterrows() if not (out_dir / f"{r['clip_id']}.npz").exists()]
    if not todo:
        print("All person-cropped transfer embeddings already cached.", flush=True)
        return

    print(f"Extracting person-cropped R(2+1)D-18 + ResNet34 for {len(todo)}/{len(df)} clips...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    r2p1 = VM.r2plus1d_18(weights=VM.R2Plus1D_18_Weights.DEFAULT)
    r2p1.fc = torch.nn.Identity()
    r2p1 = r2p1.to(device).eval()

    res34 = IM.resnet34(weights=IM.ResNet34_Weights.DEFAULT)
    res34.fc = torch.nn.Identity()
    res34 = res34.to(device).eval()

    mean_v = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std_v = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    mean_i = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_i = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    t0 = time.time()
    for idx, row in enumerate(todo, 1):
        cid = row["clip_id"]
        x1n, y1n, x2n, y2n = _person_bbox_from_pose(Path(row["cache_path"]))

        cap = cv2.VideoCapture(str(row["local_path"]))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_frames <= 0:
            n_frames = 60
        target_idxs = set(np.linspace(0, max(n_frames - 1, 0), 48).round().astype(int).tolist())
        max_ix = max(target_idxs) if target_idxs else 0
        sampled_rgb = []
        f_i = -1
        while cap.grab():
            f_i += 1
            if f_i in target_idxs:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    h, w = bgr.shape[:2]
                    px1, py1 = max(0, int(x1n * w)), max(0, int(y1n * h))
                    px2, py2 = min(w, max(px1 + 16, int(x2n * w))), min(h, max(py1 + 16, int(y2n * h)))
                    crop = bgr[py1:py2, px1:px2]
                    # Pad crop to square before resizing so aspect ratio is preserved
                    ch, cw = crop.shape[:2]
                    sd = max(ch, cw)
                    py_pad = (sd - ch) // 2
                    px_pad = (sd - cw) // 2
                    sq = cv2.copyMakeBorder(crop, py_pad, sd - ch - py_pad, px_pad, sd - cw - px_pad, cv2.BORDER_CONSTANT)
                    sampled_rgb.append(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB), (160, 160)))
            if f_i >= max_ix:
                break
        cap.release()
        while len(sampled_rgb) < 48:
            sampled_rgb.append(sampled_rgb[-1] if sampled_rgb else np.zeros((160, 160, 3), dtype=np.uint8))

        arr = np.stack(sampled_rgb[:48]).astype(np.float32) / 255.0
        with torch.no_grad():
            t_all = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2)
            t_112 = torch.nn.functional.interpolate(t_all, size=(112, 112), mode="bilinear", align_corners=False)
            clips = torch.stack(
                [
                    t_112[0:16].permute(1, 0, 2, 3),
                    t_112[16:32].permute(1, 0, 2, 3),
                    t_112[32:48].permute(1, 0, 2, 3),
                ],
                dim=0,
            )
            clips = (clips - mean_v) / std_v
            e_r2p1 = r2p1(clips)  # (3, 512)
            r2p1_vec = torch.cat([e_r2p1.mean(dim=0), e_r2p1.std(dim=0)], dim=0).cpu().numpy()

            t_224 = torch.nn.functional.interpolate(t_all[::4], size=(224, 224), mode="bilinear", align_corners=False)
            t_224 = (t_224 - mean_i) / std_i
            e_res = res34(t_224)  # (12, 512)
            res_vec = torch.cat([e_res.mean(dim=0), e_res.std(dim=0)], dim=0).cpu().numpy()

        emb_crop = np.concatenate([r2p1_vec, res_vec]).astype(np.float32)  # 2048-d
        out_npz = out_dir / f"{cid}.npz"
        tmp = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, emb_crop=emb_crop, r2p1_seq=e_r2p1.cpu().numpy().astype(np.float32), res_seq=e_res.cpu().numpy().astype(np.float32))
        tmp.replace(out_npz)
        if idx % 50 == 0 or idx == len(todo):
            print(f"  Person-cropped embeddings {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    data_dir = ML_DIR / "data"
    df = pd.read_csv(data_dir / "stratified_dataset.csv")
    extract_cropped_transfer(df, data_dir / "video_crop_cache")
