"""High-Sample Repetition + Sliding-Window Multimodal Stacking Pipeline (Steps 1-6)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from scipy.signal import find_peaks
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.erp_features import EXERCISES, FORM_LABELS, compute_erp_pair, savgol_smooth

SEED = 42
WIN_LEN = 32
STRIDE = 8
REPEATS = 2
N_SPLITS = 5


# =============================================================================
# 1 & 2. HIP-CENTERED / TORSO-NORMALIZED BIOMECHANICS + REPS + SLIDING WINDOWS
# =============================================================================
def _joint_ang(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8
    return np.arccos(np.clip(np.sum(u * v, axis=1) / den, -1.0, 1.0)) / np.pi


def _vert_tilt(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v[:, :2], axis=1) + 1e-8
    return np.arccos(np.clip(np.abs(v[:, 1]) / n, 0.0, 1.0)) / np.pi


def _compute_frame_biomechanics(t: np.ndarray, lm2d: np.ndarray, w3d: np.ndarray, aspect: float, exercise: str) -> tuple[np.ndarray, list[str], int]:
    """Compute hip-centered, torso-normalized 2D+3D trajectories (T, C) with symmetry & exercise-specific cues."""
    T = len(t)
    p2 = lm2d[:, :, :2].astype(np.float64) * np.array([aspect, 1.0])
    p3 = w3d.astype(np.float64)  # (T, 33, 3)

    mid_hp2 = 0.5 * (p2[:, 23] + p2[:, 24])
    mid_sh2 = 0.5 * (p2[:, 11] + p2[:, 12])
    torso2 = np.linalg.norm(mid_sh2 - mid_hp2, axis=1, keepdims=True) + 1e-4
    # Hip-centered, torso-length normalized 2D coordinates
    n2 = (p2 - mid_hp2[:, None, :]) / torso2[:, None, :]

    mid_hp3 = 0.5 * (p3[:, 23] + p3[:, 24])
    mid_sh3 = 0.5 * (p3[:, 11] + p3[:, 12])
    torso3 = np.linalg.norm(mid_sh3 - mid_hp3, axis=1, keepdims=True) + 1e-4
    n3 = (p3 - mid_hp3[:, None, :]) / torso3[:, None, :]

    # Core joint angles (3D)
    lk = _joint_ang(n3[:, 23], n3[:, 25], n3[:, 27])
    rk = _joint_ang(n3[:, 24], n3[:, 26], n3[:, 28])
    lh = _joint_ang(n3[:, 11], n3[:, 23], n3[:, 25])
    rh = _joint_ang(n3[:, 12], n3[:, 24], n3[:, 26])
    le = _joint_ang(n3[:, 11], n3[:, 13], n3[:, 15])
    re = _joint_ang(n3[:, 12], n3[:, 14], n3[:, 16])
    ls = _joint_ang(n3[:, 13], n3[:, 11], n3[:, 23])
    rs = _joint_ang(n3[:, 14], n3[:, 12], n3[:, 24])
    back_tilt = _vert_tilt(mid_sh2 - mid_hp2)
    body_line = 0.5 * (_joint_ang(n3[:, 11], n3[:, 23], n3[:, 27]) + _joint_ang(n3[:, 12], n3[:, 24], n3[:, 28]))

    avg_knee = 0.5 * (lk + rk)
    avg_hip = 0.5 * (lh + rh)
    avg_elbow = 0.5 * (le + re)
    avg_shldr = 0.5 * (ls + rs)
    sym_knee = np.abs(lk - rk)
    sym_elbow = np.abs(le - re)

    # Exercise-specific biomechanical error channels
    # Squat: depth (hip below knee in normalized Y), knee valgus, torso lean, heel lift
    sq_depth_y = 0.5 * (n2[:, 23, 1] + n2[:, 24, 1]) - 0.5 * (n2[:, 25, 1] + n2[:, 26, 1])
    hip_w3 = np.linalg.norm(n3[:, 23] - n3[:, 24], axis=1) + 1e-4
    knee_valgus = np.linalg.norm(n3[:, 25] - n3[:, 26], axis=1) / hip_w3
    heel_lift = 0.5 * ((n2[:, 29, 1] - n2[:, 31, 1]) + (n2[:, 30, 1] - n2[:, 32, 1]))

    # Push-up: hip sag/pike (signed sagittal offset from shoulder-ankle line), elbow flare, depth
    body_v = 0.5 * (n2[:, 27] + n2[:, 28]) - 0.5 * (n2[:, 11] + n2[:, 12])
    hip_v = 0.5 * (n2[:, 23] + n2[:, 24]) - 0.5 * (n2[:, 11] + n2[:, 12])
    hip_sag = (body_v[:, 0] * hip_v[:, 1] - body_v[:, 1] * hip_v[:, 0]) / (np.sum(body_v ** 2, axis=1) + 1e-4)
    sh_w3 = np.linalg.norm(n3[:, 11] - n3[:, 12], axis=1) + 1e-4
    elbow_flare = np.linalg.norm(n3[:, 13] - n3[:, 14], axis=1) / sh_w3
    push_depth_y = 0.5 * (n2[:, 15, 1] + n2[:, 16, 1]) - 0.5 * (n2[:, 11, 1] + n2[:, 12, 1])

    # Curl: elbow drift (upper-arm tilt + elbow-to-hip dist), body swing (nose/shoulder sway), curl range
    luarm_tilt = _vert_tilt(n2[:, 13] - n2[:, 11])
    ruarm_tilt = _vert_tilt(n2[:, 14] - n2[:, 12])
    elbow_drift = 0.5 * (np.linalg.norm(n3[:, 13] - n3[:, 23], axis=1) + np.linalg.norm(n3[:, 14] - n3[:, 24], axis=1))
    body_swing_x = n2[:, 0, 0] - 0.5 * (n2[:, 23, 0] + n2[:, 24, 0])
    min_elbow = np.minimum(le, re)

    # Symmetric & Near/Far Camera-Visibility-Ordered channels!
    lv = float(lm2d[:, [11, 13, 15, 23, 25, 27], 3].mean())
    rv = float(lm2d[:, [12, 14, 16, 24, 26, 28], 3].mean())
    near_left = lv >= rv
    n_knee = lk if near_left else rk
    f_knee = rk if near_left else lk
    n_hip = lh if near_left else rh
    f_hip = rh if near_left else lh
    n_elbow = le if near_left else re
    f_elbow = re if near_left else le
    n_shldr = ls if near_left else rs
    n_uarm = luarm_tilt if near_left else ruarm_tilt
    n_el_idx, n_hp_idx = (13, 23) if near_left else (14, 24)
    near_elbow_drift = np.linalg.norm(n3[:, n_el_idx] - n3[:, n_hp_idx], axis=1)

    # ERP channels tailored to each exercise using camera-near limb when side-occluded
    if exercise == "bodyweight-squat":
        da, dd = compute_erp_pair(0.5 * (n_hip + avg_hip), n_knee, t)
        drv_col = 0
    elif exercise == "push-up":
        da, dd = compute_erp_pair(n_shldr, n_elbow, t)
        drv_col = 29
    else:
        da, dd = compute_erp_pair(n_elbow, n_uarm, t)
        drv_col = 29

    # Paired L/R channels: (lk, rk)=[4,5], (lh, rh)=[6,7], (le, re)=[8,9], (ls, rs)=[10,11], (luarm, ruarm)=[16,17]
    cols = [
        avg_knee, avg_hip, avg_elbow, avg_shldr,          # 0..3
        lk, rk, lh, rh, le, re, ls, rs,                   # 4..11
        back_tilt, body_line, sym_knee, sym_elbow,        # 12..15
        luarm_tilt, ruarm_tilt, min_elbow,                # 16..18
        sq_depth_y, knee_valgus, heel_lift,               # 19..21
        hip_sag, elbow_flare, push_depth_y,               # 22..24
        elbow_drift, body_swing_x, da, dd,                # 25..28
        n_elbow, f_elbow, n_knee, f_knee, n_hip, n_uarm, near_elbow_drift,  # 29..35
    ]
    names = [
        "avg_knee", "avg_hip", "avg_elbow", "avg_shldr",
        "left_knee", "right_knee", "left_hip", "right_hip",
        "left_elbow", "right_elbow", "left_shldr", "right_shldr",
        "back_tilt", "body_line", "sym_knee", "sym_elbow",
        "luarm_tilt", "ruarm_tilt", "min_elbow",
        "sq_depth_y", "knee_valgus", "heel_lift",
        "hip_sag", "elbow_flare", "push_depth_y",
        "elbow_drift", "body_swing_x", "erp_angle", "erp_dist",
        "near_elbow", "far_elbow", "near_knee", "far_knee", "near_hip", "near_uarm", "near_elbow_drift",
    ]
    mat = np.column_stack(cols).astype(np.float64)
    for j in range(mat.shape[1]):
        mat[:, j] = savgol_smooth(mat[:, j])
    return mat.astype(np.float32), names, drv_col


def _window_to_tabular(win_seq: np.ndarray, win_t: np.ndarray, names: list[str]) -> np.ndarray:
    """Summarize a (32, C) rep/window trajectory into rich tabular biomechanical statistics."""
    dur = float(max(win_t[-1] - win_t[0], 0.1)) if len(win_t) >= 2 else 3.2
    dt = max(dur / max(len(win_seq) - 1, 1), 0.03)
    vel = np.diff(win_seq, axis=0) / dt

    q10 = np.percentile(win_seq, 10, axis=0)
    q50 = np.percentile(win_seq, 50, axis=0)
    q90 = np.percentile(win_seq, 90, axis=0)
    rom = np.percentile(win_seq, 95, axis=0) - np.percentile(win_seq, 5, axis=0)
    mn = np.min(win_seq, axis=0)
    mx = np.max(win_seq, axis=0)
    sd = np.std(win_seq, axis=0)
    v_mean = np.mean(np.abs(vel), axis=0)
    v_p90 = np.percentile(np.abs(vel), 90, axis=0)
    return np.concatenate([q10, q50, q90, rom, mn, mx, sd, v_mean, v_p90, [dur]]).astype(np.float32)


def _resample_window(arr: np.ndarray, t: np.ndarray, target_len: int = WIN_LEN) -> tuple[np.ndarray, np.ndarray]:
    if len(arr) == target_len:
        return arr.astype(np.float32), t.astype(np.float64)
    g0 = np.linspace(0.0, 1.0, len(arr))
    g1 = np.linspace(0.0, 1.0, target_len)
    seq = np.column_stack([np.interp(g1, g0, arr[:, c]) for c in range(arr.shape[1])]).astype(np.float32)
    t_res = np.interp(g1, g0, t).astype(np.float64)
    return seq, t_res


def build_samples_for_exercise(df_manifest: pd.DataFrame, data_dir: Path, saved_dir: Path, exercise: str) -> dict[str, Any]:
    """Generate rep-segmented + sliding-window (32 frames, stride 8) + clip-level Pose+Canon3D features."""
    ds = joblib.load(saved_dir / "prepared_datasets.joblib")["form_classification"][exercise]
    clip_tab_map = {cid: vec for cid, vec in zip(ds["clip_ids"], ds["X_tab"])}

    sub_df = df_manifest[df_manifest["exercise"] == exercise].reset_index(drop=True)
    seqs, tabs, clip_tabs, y_list, clip_ids, subj_ids = [], [], [], [], [], []

    for _, row in sub_df.iterrows():
        cid = row["clip_id"]
        pid = row["participant"]
        label = FORM_LABELS[row["label"]]
        z = np.load(data_dir / "pose_cache" / f"{cid}.npz")
        t, lm2d, w3d, aspect = z["t"], z["lm2d"], z["w3d"], float(z["aspect"])
        ctab = clip_tab_map[cid]

        mat, names, drv_col = _compute_frame_biomechanics(t, lm2d, w3d, aspect, exercise)
        drv = mat[:, drv_col]
        rom = float(np.percentile(drv, 95) - np.percentile(drv, 5))

        sample_spans: list[tuple[int, int]] = []
        # A) Repetition segmentation via peaks & valleys on primary joint angle
        peaks, _ = find_peaks(drv, prominence=max(0.04, 0.22 * rom), distance=6)
        valleys, _ = find_peaks(-drv, prominence=max(0.04, 0.22 * rom), distance=6)
        pts = valleys if len(valleys) >= len(peaks) else peaks
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a >= 5:
                sample_spans.append((int(a), int(b + 1)))

        # B) Sliding windows (32 frames, stride 8)
        L = len(mat)
        if L <= WIN_LEN:
            sample_spans.append((0, L))
        else:
            for st in range(0, L - WIN_LEN + 1, STRIDE):
                sample_spans.append((st, st + WIN_LEN))
            if (L - WIN_LEN) % STRIDE != 0:
                sample_spans.append((L - WIN_LEN, L))

        for a, b in sample_spans:
            w_seq, w_t = _resample_window(mat[a:b], t[a:b], WIN_LEN)
            seqs.append(w_seq)
            tabs.append(_window_to_tabular(w_seq, w_t, names))
            clip_tabs.append(ctab)
            y_list.append(label)
            clip_ids.append(cid)
            subj_ids.append(pid)

    return {
        "X_seq": np.stack(seqs),
        "X_tab": np.stack(tabs),
        "X_clip": np.stack(clip_tabs),
        "y": np.asarray(y_list, dtype=int),
        "clip_ids": np.asarray(clip_ids),
        "subjects": np.asarray(subj_ids),
        "n_clips": len(sub_df),
    }


# =============================================================================
# 3 & 4. 10x TRAIN-ONLY VECTORIZED AUGMENTATION + PYTORCH 1D-CNN / BiLSTM
# =============================================================================
def augment_sequences_10x(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """10x training-only augmentation: time-warp, jitter, scaling, L/R mirroring, frame dropout."""
    rng = np.random.RandomState(seed)
    N, T, C = X.shape
    out_x, out_y = [X], [y]
    # L/R paired column indices to swap cleanly on horizontal mirror
    swap_pairs = [(4, 5), (6, 7), (8, 9), (10, 11), (16, 17)]
    src = np.linspace(0.0, 1.0, T)

    for k in range(9):
        xk = X.copy()
        # 1. Scaling (amplitude jitter 0.88 - 1.12)
        scale = rng.uniform(0.88, 1.12, size=(N, 1, C)).astype(np.float32)
        xk *= scale
        # 2. Additive Gaussian jitter
        xk += rng.normal(0.0, 0.025, size=xk.shape).astype(np.float32)
        # 3. Vectorized Time-warp (smooth quadratic stretch per sample)
        if k % 2 == 0:
            alpha = rng.uniform(-0.22, 0.22, size=(N, 1))
            grid = np.clip(src[None, :] + alpha * src[None, :] * (1.0 - src[None, :]), 0.0, 1.0)
            idx = grid * (T - 1)
            lo = np.floor(idx).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            w = (idx - lo)[:, :, None]
            rows = np.arange(N)[:, None]
            xk = (1.0 - w) * xk[rows, lo] + w * xk[rows, hi]
        # 4. Horizontal L/R Mirroring (50% of augmented copies)
        flip_mask = rng.rand(N) < 0.5
        if flip_mask.any():
            for c1, c2 in swap_pairs:
                tmp = xk[flip_mask, :, c1].copy()
                xk[flip_mask, :, c1] = xk[flip_mask, :, c2]
                xk[flip_mask, :, c2] = tmp
            xk[flip_mask, :, 26] *= -1.0  # body_swing_x sign
        # 5. Frame dropout (10% frames zeroed)
        drop = rng.rand(N, T, 1) < 0.10
        xk = np.where(drop, 0.0, xk).astype(np.float32)
        out_x.append(xk)
        out_y.append(y)

    return np.concatenate(out_x, axis=0), np.concatenate(out_y, axis=0)


class SeqCNNBiLSTM(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(64, 48, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(192, 48),
            nn.GELU(),
            nn.Linear(48, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


def train_predict_seq_dl(X_tr: np.ndarray, y_tr: np.ndarray, X_eval: np.ndarray, epochs: int = 10, seed: int = SEED) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-5)

    X_tr_aug, y_tr_aug = augment_sequences_10x((X_tr - mu) / sd, y_tr, seed=seed)
    X_ev_n = ((X_eval - mu) / sd).astype(np.float32)

    x_gpu = torch.from_numpy(X_tr_aug).to(device)
    y_gpu = torch.from_numpy(y_tr_aug).long().to(device)
    mdl = SeqCNNBiLSTM(X_tr.shape[2]).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1.8e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w_pos = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], device=device))

    bs = 1024
    n_tot = len(x_gpu)
    for _ in range(epochs):
        mdl.train()
        perm = torch.randperm(n_tot, device=device)
        for st in range(0, n_tot, bs):
            idx = perm[st:st + bs]
            opt.zero_grad()
            l = loss_fn(mdl(x_gpu[idx]), y_gpu[idx])
            l.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sched.step()

    mdl.eval()
    probs = []
    with torch.no_grad():
        for st in range(0, len(X_ev_n), 1024):
            bx = torch.from_numpy(X_ev_n[st:st + 1024]).to(device)
            probs.append(torch.softmax(mdl(bx), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


# =============================================================================
# 5 & 6. OOF STACKING (CLIP + WINDOW BIOMECHANICS), CALIBRATION & REPEATED GROUP-KFOLD
# =============================================================================
def _fit_base_models(X_tab_tr, X_seq_tr, X_clip_tr, cids_tr, y_tr, X_tab_ev, X_seq_ev, X_clip_ev, cids_ev, seed: int) -> np.ndarray:
    # Window-level models
    win_et = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("clf", ExtraTreesClassifier(180, max_depth=7, min_samples_leaf=4, random_state=seed, class_weight="balanced", n_jobs=-1)),
    ]).fit(X_tab_tr, y_tr)
    win_xgb = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(n_estimators=140, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=6.0, tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1)),
    ]).fit(X_tab_tr, y_tr)
    win_lgb = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", LGBMClassifier(n_estimators=140, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=15, random_state=seed, class_weight="balanced", verbose=-1, n_jobs=-1)),
    ]).fit(X_tab_tr, y_tr)

    # Clip-level Pose + Canon3D models (fitted strictly on unique training clips)
    _, u_tr = np.unique(cids_tr, return_index=True)
    clip_et = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(1e-9)),
        ("sc", RobustScaler()),
        ("sel", SelectKBest(f_classif, k=35)),
        ("clf", ExtraTreesClassifier(400, max_depth=5, min_samples_leaf=2, random_state=seed, class_weight="balanced", n_jobs=-1)),
    ]).fit(X_clip_tr[u_tr], y_tr[u_tr])
    clip_lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(1e-9)),
        ("sc", RobustScaler()),
        ("sel", SelectKBest(f_classif, k=30)),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=seed)),
    ]).fit(X_clip_tr[u_tr], y_tr[u_tr])

    # Evaluate clip models on unique eval clips then map back cleanly by cid
    u_cids_ev, u_ev_idx = np.unique(cids_ev, return_index=True)
    cet_map = dict(zip(u_cids_ev, clip_et.predict_proba(X_clip_ev[u_ev_idx])[:, 1]))
    clr_map = dict(zip(u_cids_ev, clip_lr.predict_proba(X_clip_ev[u_ev_idx])[:, 1]))

    p_wet = win_et.predict_proba(X_tab_ev)[:, 1]
    p_wxgb = win_xgb.predict_proba(X_tab_ev)[:, 1]
    p_wlgb = win_lgb.predict_proba(X_tab_ev)[:, 1]
    p_cet = np.array([cet_map[c] for c in cids_ev], dtype=np.float64)
    p_clr = np.array([clr_map[c] for c in cids_ev], dtype=np.float64)
    p_dl = train_predict_seq_dl(X_seq_tr, y_tr, X_seq_ev, epochs=8, seed=seed)
    return np.column_stack([p_wet, p_wxgb, p_wlgb, p_cet, p_clr, p_dl])


def evaluate_repeated_groupkfold(exercise: str, bundle: dict[str, Any]) -> dict[str, Any]:
    X_tab, X_seq, X_clip = bundle["X_tab"], bundle["X_seq"], bundle["X_clip"]
    y, subjects, cids = bundle["y"], bundle["subjects"], bundle["clip_ids"]

    uniq_subj = np.array(sorted(np.unique(subjects)))
    clip_y_true_all, clip_p_ens_all, clip_pred_all = [], [], []
    win_y_true_all, win_pred_all = [], []
    base_names = ("Win_ExtraTrees", "Win_XGBoost", "Win_LightGBM", "Clip_ExtraTrees", "Clip_LogReg", "CNN_BiLSTM")
    base_clip_preds = {k: [] for k in base_names}
    chosen_thresholds = []

    for rep in range(REPEATS):
        rng = np.random.RandomState(SEED + rep * 37)
        perm_subj = rng.permutation(uniq_subj)
        subj_to_fold = {s: i % N_SPLITS for i, s in enumerate(perm_subj)}
        folds = np.array([subj_to_fold[s] for s in subjects])

        for f in range(N_SPLITS):
            te_m = folds == f
            tr_m = ~te_m

            tr_subj = np.array([s for s in uniq_subj if subj_to_fold[s] != f])
            s2in = {s: i % 3 for i, s in enumerate(tr_subj)}
            inner_f = np.array([s2in.get(s, -1) for s in subjects])

            oof_meta = np.zeros((tr_m.sum(), len(base_names)), dtype=np.float64)
            tr_idx = np.flatnonzero(tr_m)
            for inf in range(3):
                in_va = inner_f[tr_idx] == inf
                in_tr = ~in_va
                i_tr, i_va = tr_idx[in_tr], tr_idx[in_va]
                oof_meta[in_va] = _fit_base_models(
                    X_tab[i_tr], X_seq[i_tr], X_clip[i_tr], cids[i_tr], y[i_tr],
                    X_tab[i_va], X_seq[i_va], X_clip[i_va], cids[i_va], seed=SEED + rep * 10 + inf,
                )

            # Aggregate inner OOF predictions strictly at CLIP level (equal weight per video, zero long-clip bias!)
            tr_df = pd.DataFrame({"cid": cids[tr_m], "y": y[tr_m]})
            for bi, bn in enumerate(base_names):
                tr_df[bn] = oof_meta[:, bi]
            tr_clip = tr_df.groupby("cid", as_index=False).mean()
            X_meta_tr = tr_clip[list(base_names)].to_numpy()
            y_meta_tr = tr_clip["y"].astype(int).to_numpy()

            # Fit regularized L2 stacking meta-learner on clip-level OOF predictions
            meta = LogisticRegression(C=0.4, class_weight="balanced", random_state=SEED).fit(X_meta_tr, y_meta_tr)
            oof_clip_p = meta.predict_proba(X_meta_tr)[:, 1]

            best_thr, best_acc = 0.50, -1.0
            for thr in np.linspace(0.35, 0.65, 31):
                acc = float(accuracy_score(y_meta_tr, (oof_clip_p >= thr).astype(int)))
                if acc > best_acc + 1e-6 or (abs(acc - best_acc) <= 1e-6 and abs(thr - 0.50) < abs(best_thr - 0.50)):
                    best_acc, best_thr = acc, float(thr)
            chosen_thresholds.append(best_thr)

            te_meta = _fit_base_models(
                X_tab[tr_m], X_seq[tr_m], X_clip[tr_m], cids[tr_m], y[tr_m],
                X_tab[te_m], X_seq[te_m], X_clip[te_m], cids[te_m], seed=SEED + rep * 10 + f,
            )
            win_stack_p = meta.predict_proba(te_meta)[:, 1]
            print(f"    Rep {rep+1}/{REPEATS} Fold {f+1}/{N_SPLITS} done (thr={best_thr:.2f})", flush=True)

            win_y_true_all.extend(y[te_m].tolist())
            win_pred_all.extend((win_stack_p >= best_thr).astype(int).tolist())

            te_df = pd.DataFrame({"cid": cids[te_m], "y": y[te_m]})
            for bi, bn in enumerate(base_names):
                te_df[bn] = te_meta[:, bi]
            te_clip = te_df.groupby("cid", as_index=False).mean()
            yc = te_clip["y"].astype(int).to_numpy()
            clip_p_ens = meta.predict_proba(te_clip[list(base_names)].to_numpy())[:, 1]

            clip_y_true_all.extend(yc.tolist())
            clip_p_ens_all.extend(clip_p_ens.tolist())
            clip_pred_all.extend((clip_p_ens >= best_thr).astype(int).tolist())
            for bn in base_names:
                base_clip_preds[bn].extend(te_clip[bn].to_numpy().tolist())

    yc_all = np.asarray(clip_y_true_all)
    pc_all = np.asarray(clip_p_ens_all)
    pr_all = np.asarray(clip_pred_all)
    cm = confusion_matrix(yc_all, pr_all, labels=[0, 1]).tolist()

    return {
        "exercise": exercise,
        "total_samples": int(len(y)),
        "unique_clips": int(bundle["n_clips"]),
        "repeats_x_folds": f"{REPEATS}x{N_SPLITS} GroupKFold(participant)",
        "mean_threshold": round(float(np.mean(chosen_thresholds)), 3),
        "window_level_accuracy": round(float(accuracy_score(win_y_true_all, win_pred_all)), 4),
        "clip_accuracy": round(float(accuracy_score(yc_all, pr_all)), 4),
        "clip_precision": round(float(precision_score(yc_all, pr_all, average="macro", zero_division=0)), 4),
        "clip_recall": round(float(recall_score(yc_all, pr_all, average="macro", zero_division=0)), 4),
        "clip_f1": round(float(f1_score(yc_all, pr_all, average="macro", zero_division=0)), 4),
        "clip_auc": round(float(roc_auc_score(yc_all, pc_all)), 4),
        "confusion_matrix": cm,
        "base_model_clip_aucs": {nm: round(float(roc_auc_score(yc_all, v)), 4) for nm, v in base_clip_preds.items()},
        "base_model_clip_accs": {nm: round(float(accuracy_score(yc_all, np.asarray(v) >= 0.5)), 4) for nm, v in base_clip_preds.items()},
    }


def main() -> None:
    data_dir = ML_DIR / "data"
    saved_dir = ML_DIR / "saved_models"
    df_manifest = pd.read_csv(data_dir / "stratified_dataset.csv")

    all_res = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    print("\n=== High-Sample Rep + 32-Frame Window Repeated GroupKFold Pipeline ===", flush=True)
    for idx, ex in enumerate(EXERCISES):
        bundle = build_samples_for_exercise(df_manifest, data_dir, saved_dir, ex)
        print(f"\n[{ex}] Generated {len(bundle['y'])} samples from {bundle['n_clips']} clips...", flush=True)
        res = evaluate_repeated_groupkfold(ex, bundle)
        all_res.append(res)
        print(
            f"  Stacked Ensemble -> Clip Acc={res['clip_accuracy']:.2%} (Win={res['window_level_accuracy']:.2%}) | "
            f"Prec={res['clip_precision']:.4f} Rec={res['clip_recall']:.4f} F1={res['clip_f1']:.4f} AUC={res['clip_auc']:.4f} | "
            f"Mean Thr={res['mean_threshold']} | CM={res['confusion_matrix']}",
            flush=True,
        )
        print(f"  Base Clip Accs: {res['base_model_clip_accs']} | Base AUCs: {res['base_model_clip_aucs']}", flush=True)

        cm = np.asarray(res["confusion_matrix"])
        axes[idx].imshow(cm, cmap="Blues", vmin=0)
        axes[idx].set_xticks([0, 1]); axes[idx].set_yticks([0, 1])
        axes[idx].set_xticklabels(["good", "incorrect"]); axes[idx].set_yticklabels(["good", "incorrect"])
        for ri in range(2):
            for ci in range(2):
                axes[idx].text(ci, ri, str(cm[ri, ci]), ha="center", va="center", color="white" if cm[ri, ci] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
        axes[idx].set_title(f"{ex}\nClip Acc {res['clip_accuracy']:.1%} | AUC {res['clip_auc']:.3f}")

    plt.tight_layout()
    fig.savefig(saved_dir / "plots" / "high_sample_confusion_matrices.png", dpi=150)
    plt.close(fig)
    (saved_dir / "high_sample_report.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
