"""Extract Kinetics-400 Video Swin Transformer (swin3d_t) person-cropped embeddings."""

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


def extract_swin3d(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in df.iterrows() if not (out_dir / f"{r['clip_id']}.npz").exists()]
    if not todo:
        print("All Swin3D-T embeddings already cached.", flush=True)
        return

    print(f"Extracting Kinetics-400 Swin3D-T for {len(todo)}/{len(df)} clips...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    swin = VM.swin3d_t(weights=VM.Swin3D_T_Weights.KINETICS400_V1)
    swin.head = torch.nn.Identity()
    swin = swin.to(device).eval()

    mean_v = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
    std_v = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)

    t0 = time.time()
    for idx, row in enumerate(todo, 1):
        cid = row["clip_id"]
        x1n, y1n, x2n, y2n = _person_bbox_from_pose(Path(row["cache_path"]))
        cap = cv2.VideoCapture(str(row["local_path"]))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 60
        target_idxs = set(np.linspace(0, max(nf - 1, 0), 32).round().astype(int).tolist())
        max_ix = max(target_idxs) if target_idxs else 0
        rgb_list = []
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
                    rgb_list.append(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB), (224, 224)))
            if fi >= max_ix:
                break
        cap.release()
        while len(rgb_list) < 32:
            rgb_list.append(rgb_list[-1] if rgb_list else np.zeros((224, 224, 3), dtype=np.uint8))

        arr = np.stack(rgb_list[:32]).astype(np.float32) / 255.0  # (32, 224, 224, 3)
        with torch.no_grad():
            t_all = torch.from_numpy(arr).to(device).permute(3, 0, 1, 2)  # (3, 32, 224, 224)
            clips = torch.stack([t_all[:, 0:16], t_all[:, 16:32]], dim=0)  # (2, 3, 16, 224, 224)
            clips = (clips - mean_v) / std_v
            with torch.amp.autocast("cuda"):
                es = swin(clips)  # (2, 768)
            vec = torch.cat([es.mean(dim=0), es.std(dim=0)], dim=0).float().cpu().numpy().astype(np.float32)

        out_npz = out_dir / f"{cid}.npz"
        tmp = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, emb_swin=vec)
        tmp.replace(out_npz)
        if idx % 60 == 0 or idx == len(todo):
            print(f"  Swin3D-T {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    data_dir = ML_DIR / "data"
    df = pd.read_csv(data_dir / "stratified_dataset.csv")
    extract_swin3d(df, data_dir / "swin3d_cache")
