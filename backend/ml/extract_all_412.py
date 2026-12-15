"""Extract and cache BlazePose 2D+3D landmarks AND GPU R3D-18 + MobileNetV3 embeddings for all 412 clips."""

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

from ml.data_pipeline import assign_stratified_splits, extract_and_cache_poses


def extract_video_embeddings(manifest_df: pd.DataFrame, emb_cache_dir: Path) -> None:
    emb_cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in manifest_df.iterrows() if not (emb_cache_dir / f"{r['clip_id']}.npz").exists()]
    if not todo:
        print("All video embeddings already cached.", flush=True)
        return

    print(f"Extracting GPU R3D-18 + MobileNetV3 embeddings for {len(todo)}/{len(manifest_df)} clips...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    r3d = VM.r3d_18(weights=VM.R3D_18_Weights.DEFAULT)
    r3d.fc = torch.nn.Identity()
    r3d = r3d.to(device).eval()

    mnet = IM.mobilenet_v3_small(weights=IM.MobileNet_V3_Small_Weights.DEFAULT)
    mnet.classifier = torch.nn.Identity()
    mnet = mnet.to(device).eval()

    mean_v = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std_v = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    mean_i = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_i = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    t0 = time.time()
    for idx, row in enumerate(todo, 1):
        cid = row["clip_id"]
        out_npz = emb_cache_dir / f"{cid}.npz"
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
                    sampled_rgb.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (160, 160)))
            if f_i >= max_ix:
                break
        cap.release()
        while len(sampled_rgb) < 48:
            sampled_rgb.append(sampled_rgb[-1] if sampled_rgb else np.zeros((160, 160, 3), dtype=np.uint8))
        arr = np.stack(sampled_rgb[:48]).astype(np.float32) / 255.0  # (48, 160, 160, 3)

        with torch.no_grad():
            t_all = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2)  # (48, 3, 160, 160)
            # 3 overlapping 16-frame clips at 112x112 for R3D-18
            t_112 = torch.nn.functional.interpolate(t_all, size=(112, 112), mode="bilinear", align_corners=False)
            c1 = t_112[0:16].permute(1, 0, 2, 3)
            c2 = t_112[16:32].permute(1, 0, 2, 3)
            c3 = t_112[32:48].permute(1, 0, 2, 3)
            clips = (torch.stack([c1, c2, c3], dim=0) - mean_v) / std_v
            e_r3d = r3d(clips)  # (3, 512)
            r3d_vec = torch.cat([e_r3d.mean(dim=0), e_r3d.std(dim=0)], dim=0).cpu().numpy()

            # 12 frames at 224x224 for MobileNetV3
            t_224 = torch.nn.functional.interpolate(t_all[::4], size=(224, 224), mode="bilinear", align_corners=False)
            t_224 = (t_224 - mean_i) / std_i
            e_mn = mnet(t_224)  # (12, 576)
            mnet_vec = torch.cat([e_mn.mean(dim=0), e_mn.std(dim=0)], dim=0).cpu().numpy()

        emb = np.concatenate([r3d_vec, mnet_vec]).astype(np.float32)  # 2176-d
        tmp = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, emb=emb, r3d_seq=e_r3d.cpu().numpy().astype(np.float32), mnet_seq=e_mn.cpu().numpy().astype(np.float32))
        tmp.replace(out_npz)
        if idx % 40 == 0 or idx == len(todo):
            print(f"  Video embeddings {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    data_dir = ML_DIR / "data"
    saved_dir = ML_DIR / "saved_models"
    manifest_csv = data_dir / "downloaded_clips_manifest.csv"
    pose_model = saved_dir / "pose_landmarker_full.task"

    print("1) Extracting BlazePose 2D+3D landmarks for all 412 clips...", flush=True)
    df_pose = extract_and_cache_poses(manifest_csv, pose_model, data_dir / "pose_cache")
    df_split = assign_stratified_splits(df_pose)
    df_split.to_csv(data_dir / "stratified_dataset.csv", index=False)
    print(f"Assessed clips: {len(df_split)} / {len(df_pose)}", flush=True)
    print(pd.crosstab(df_split["exercise"], df_split["split"]))

    print("2) Extracting GPU R3D-18 + MobileNetV3 embeddings for all 412 clips...", flush=True)
    extract_video_embeddings(df_split, data_dir / "video_emb_cache")
    print("Done extracting 412-clip multimodal cache!", flush=True)
