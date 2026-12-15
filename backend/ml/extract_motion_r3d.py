"""Extract background-free person-cropped Motion-Difference R3D-18 + Optical-Flow embeddings."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models.video as VM

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.extract_person_crop_transfer import _person_bbox_from_pose


def extract_motion_r3d(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in df.iterrows() if not (out_dir / f"{r['clip_id']}.npz").exists()]
    if not todo:
        print("All motion R3D embeddings already cached.", flush=True)
        return

    print(f"Extracting background-free Motion-Diff R3D-18 for {len(todo)}/{len(df)} clips...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r3d = VM.r3d_18(weights=VM.R3D_18_Weights.DEFAULT)
    r3d.fc = torch.nn.Identity()
    r3d = r3d.to(device).eval()

    mean_v = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std_v = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    t0 = time.time()
    for idx, row in enumerate(todo, 1):
        cid = row["clip_id"]
        x1n, y1n, x2n, y2n = _person_bbox_from_pose(Path(row["cache_path"]))
        cap = cv2.VideoCapture(str(row["local_path"]))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 60
        target_idxs = set(np.linspace(0, max(nf - 1, 0), 49).round().astype(int).tolist())
        max_ix = max(target_idxs) if target_idxs else 0
        gray_crops = []
        fi = -1
        while cap.grab():
            fi += 1
            if fi in target_idxs:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    h, w = bgr.shape[:2]
                    px1, py1 = max(0, int(x1n * w)), max(0, int(y1n * h))
                    px2, py2 = min(w, max(px1 + 16, int(x2n * w))), min(h, max(py1 + 16, int(y2n * h)))
                    crop = bgr[py1:py2, px1:px2]
                    ch, cw = crop.shape[:2]
                    sd = max(ch, cw)
                    sq = cv2.copyMakeBorder(crop, (sd - ch) // 2, sd - ch - (sd - ch) // 2, (sd - cw) // 2, sd - cw - (sd - cw) // 2, cv2.BORDER_CONSTANT)
                    g = cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), (112, 112)).astype(np.float32) / 255.0
                    gray_crops.append(g)
            if fi >= max_ix:
                break
        cap.release()
        while len(gray_crops) < 49:
            gray_crops.append(gray_crops[-1] if gray_crops else np.zeros((112, 112), dtype=np.float32))

        g_arr = np.stack(gray_crops[:49])  # (49, 112, 112)
        # 3-channel motion tensor: [|I_{t+1}-I_t|, |I_{t+2}-I_t|, edge_motion] -> zero static walls/clothes!
        d1 = np.abs(g_arr[1:] - g_arr[:-1])
        d2 = np.abs(np.roll(g_arr, -2, axis=0)[:-1] - g_arr[:-1])
        d_norm = np.clip(d1 * 3.5, 0.0, 1.0)
        d2_norm = np.clip(d2 * 3.0, 0.0, 1.0)
        signed = np.clip(0.5 + 2.0 * (g_arr[1:] - g_arr[:-1]), 0.0, 1.0)
        mot = np.stack([d_norm, d2_norm, signed], axis=1)  # (48, 3, 112, 112)

        with torch.no_grad():
            t_m = torch.from_numpy(mot).to(device)
            clips = torch.stack(
                [
                    t_m[0:16].permute(1, 0, 2, 3),
                    t_m[16:32].permute(1, 0, 2, 3),
                    t_m[32:48].permute(1, 0, 2, 3),
                ],
                dim=0,
            )
            clips = (clips - mean_v) / std_v
            em = r3d(clips)  # (3, 512)
            vec = torch.cat([em.mean(dim=0), em.std(dim=0)], dim=0).cpu().numpy().astype(np.float32)

        out_npz = out_dir / f"{cid}.npz"
        tmp = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, emb_mot=vec, mot_seq=em.cpu().numpy().astype(np.float32))
        tmp.replace(out_npz)
        if idx % 60 == 0 or idx == len(todo):
            print(f"  Motion-Diff R3D {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    data_dir = ML_DIR / "data"
    df = pd.read_csv(data_dir / "stratified_dataset.csv")
    extract_motion_r3d(df, data_dir / "motion_r3d_cache")
