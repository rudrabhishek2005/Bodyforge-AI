"""Data pipeline: pose extraction, caching, EDA plots, and leakage-free stratified splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.blazepose_tflite import BlazePoseExtractor
from ml.erp_features import (
    EXERCISES,
    EXERCISE_SIGNALS,
    FORM_LABELS,
    build_tabular_features,
    build_universal_sequence,
    compute_erp_pair,
    extract_exercise_frame,
    savgol_smooth,
)

SEED = 42
SEQ_LEN = 96


def _extract_single_pose(args: tuple) -> dict | None:
    row, pose_model_path, cache_dir, sample_ms = args
    video_path = Path(row["local_path"])
    if not video_path.exists():
        return None
    npz_path = Path(cache_dir) / f"{row['clip_id']}.npz"
    if not npz_path.exists():
        try:
            extractor = BlazePoseExtractor(Path(pose_model_path))
            t, lm2d, w3d, aspect, sampled = extractor.extract_video(video_path, sample_ms=sample_ms)
            tmp = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, t=t, lm2d=lm2d, w3d=w3d, aspect=np.float32(aspect), sampled=np.int32(sampled))
            tmp.replace(npz_path)
        except Exception as exc:
            print(f"  [pose skip] {row['clip_id']}: {exc}", flush=True)
            return None

    with np.load(npz_path, allow_pickle=False) as z:
        t = z["t"]
        lm2d = z["lm2d"]
        w3d = z["w3d"]
        aspect = float(z["aspect"])
        sampled = int(z["sampled"])

    ex = row["exercise"]
    valid_ex = sum(
        1 for f_idx in range(len(lm2d))
        if extract_exercise_frame(lm2d[f_idx], aspect=aspect, exercise=ex, world_3d=w3d[f_idx]) is not None
    )
    assessed = valid_ex >= 6 and (valid_ex / max(sampled, 1)) >= 0.20
    return {
        **row,
        "cache_path": str(npz_path),
        "sampled_frames": sampled,
        "pose_frames": len(t),
        "usable_frames": valid_ex,
        "pose_coverage": valid_ex / max(sampled, 1),
        "duration_s": float(t[-1] - t[0]) if len(t) >= 2 else 0.0,
        "assessed": bool(assessed),
    }


def extract_and_cache_poses(
    manifest_csv: Path,
    pose_model_path: Path,
    cache_dir: Path,
    sample_ms: int = 100,
) -> pd.DataFrame:
    """Extract BlazePose 2D+3D landmarks for each video in parallel and cache as .npz."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_csv)
    tasks = [(row.to_dict(), str(pose_model_path), str(cache_dir), sample_ms) for _, row in df.iterrows()]
    records = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_extract_single_pose, task) for task in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                records.append(res)
                if len(records) % 15 == 0 or len(records) == len(tasks):
                    print(f"  Pose cached {len(records)}/{len(tasks)} clips...", flush=True)

    out_df = pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)
    out_df.to_csv(cache_dir.parent / "pose_manifest.csv", index=False)
    return out_df


def assign_stratified_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Create leakage-free participant-disjoint stratified ~70/15/15 train/validation/test split."""
    assessed = df.loc[df["assessed"]].copy().reset_index(drop=True)
    parts = sorted(assessed["participant"].unique())
    rng = np.random.RandomState(seed)
    perm = [parts[i] for i in rng.permutation(len(parts))]

    n_te = max(3, int(round(0.15 * len(perm))))
    n_va = max(3, int(round(0.15 * len(perm))))
    te_parts = set(perm[:n_te])
    va_parts = set(perm[n_te : n_te + n_va])
    assessed["split"] = [
        "test" if p in te_parts else ("validation" if p in va_parts else "train")
        for p in assessed["participant"]
    ]

    # Assert zero duplicate fingerprints, zero clip leakage, and zero participant leakage
    assert assessed["fingerprint"].is_unique, "Duplicate video fingerprint detected!"
    tr_ids = set(assessed.loc[assessed.split == "train", "clip_id"])
    va_ids = set(assessed.loc[assessed.split == "validation", "clip_id"])
    te_ids = set(assessed.loc[assessed.split == "test", "clip_id"])
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)

    tr_p = set(assessed.loc[assessed.split == "train", "participant"])
    va_p = set(assessed.loc[assessed.split == "validation", "participant"])
    te_p = set(assessed.loc[assessed.split == "test", "participant"])
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)
    return assessed


def build_feature_datasets(assessed_df: pd.DataFrame, data_dir: Path | None = None) -> dict:
    """Build universal sequence tensors (for exercise recognition) and per-exercise sequences + tabular features."""
    univ_seqs, univ_tabs, univ_labels, univ_splits, univ_groups, univ_cids = [], [], [], [], [], []
    per_ex = {ex: {"seqs": [], "tabs": [], "labels": [], "splits": [], "groups": [], "clip_ids": [], "views": [], "names": None} for ex in EXERCISES}

    for _, row in assessed_df.iterrows():
        with np.load(row["cache_path"], allow_pickle=False) as z:
            t = z["t"]
            lm2d = z["lm2d"]
            w3d = z["w3d"]
            aspect = float(z["aspect"])

        ex = row["exercise"]
        _, univ_seq = build_universal_sequence(t, lm2d, aspect=aspect, world_3d=w3d, seq_len=SEQ_LEN)

        # Universal tabular summary (8 stats * 18 channels = 144 features)
        u_tab = []
        for c in range(univ_seq.shape[1]):
            col = univ_seq[:, c]
            q10, q50, q90 = np.percentile(col, [10, 50, 90])
            d = np.diff(col)
            u_tab.extend([
                float(q10), float(q50), float(q90), float(q90 - q10),
                float(np.mean(col)), float(np.std(col)),
                float(np.mean(np.abs(d))), float(np.max(np.abs(d))),
            ])
        univ_seqs.append(univ_seq)
        univ_tabs.append(np.asarray(u_tab, dtype=np.float32))
        univ_labels.append(EXERCISES.index(ex))
        univ_splits.append(row["split"])
        univ_groups.append(row["participant"])
        univ_cids.append(row["clip_id"])

        # Exercise-specific frame matrix
        ex_rows, ex_t = [], []
        for f_idx in range(len(lm2d)):
            vec = extract_exercise_frame(lm2d[f_idx], aspect=aspect, exercise=ex, world_3d=w3d[f_idx])
            if vec is not None:
                ex_rows.append(vec)
                ex_t.append(t[f_idx])
        ex_arr = np.vstack(ex_rows).astype(np.float64)
        ex_times = np.asarray(ex_t, dtype=np.float64)
        tab_vec, tab_names = build_tabular_features(
            ex_times, ex_arr, univ_seq, ex, landmarks_2d=lm2d, world_3d=w3d
        )

        # Build sequence tensor for DL (ex_signals + first 3 ERP angle/dist channels)
        idx = np.arange(len(ex_arr))
        clean_arr = ex_arr.copy()
        for c in range(clean_arr.shape[1]):
            ok = np.isfinite(clean_arr[:, c])
            if ok.sum() >= 2:
                clean_arr[:, c] = savgol_smooth(np.interp(idx, idx[ok], clean_arr[ok, c]))
            elif ok.sum() == 1:
                clean_arr[:, c] = clean_arr[ok, c][0]
            else:
                clean_arr[:, c] = 0.0

        if ex == "bodyweight-squat":
            p1a, p1d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 0], ex_times)
            p2a, p2d = compute_erp_pair(clean_arr[:, 0], clean_arr[:, 2], ex_times)
        elif ex == "push-up":
            p1a, p1d = compute_erp_pair(clean_arr[:, 2], clean_arr[:, 0], ex_times)
            p2a, p2d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 0], ex_times)
        else:
            p1a, p1d = compute_erp_pair(clean_arr[:, 0], clean_arr[:, 5], ex_times)
            p2a, p2d = compute_erp_pair(clean_arr[:, 1], clean_arr[:, 6], ex_times)

        seq_raw = np.column_stack([clean_arr, p1a, p1d, p2a, p2d])
        g_src = np.linspace(0.0, 1.0, len(seq_raw))
        g_dst = np.linspace(0.0, 1.0, SEQ_LEN)
        ex_seq = np.column_stack([np.interp(g_dst, g_src, seq_raw[:, c]) for c in range(seq_raw.shape[1])]).astype(np.float32)

        bucket = per_ex[ex]
        bucket["seqs"].append(ex_seq)
        bucket["tabs"].append(tab_vec)
        bucket["labels"].append(FORM_LABELS[row["label"]])
        bucket["splits"].append(row["split"])
        bucket["groups"].append(row["participant"])
        bucket["clip_ids"].append(row["clip_id"])
        bucket["views"].append(row["view"])
        bucket["names"] = tab_names

    data = {
        "exercise_recognition": {
            "X_seq": np.stack(univ_seqs),
            "X_tab": np.stack(univ_tabs),
            "y": np.asarray(univ_labels, dtype=int),
            "splits": np.asarray(univ_splits),
            "groups": np.asarray(univ_groups),
            "clip_ids": np.asarray(univ_cids),
            "classes": list(EXERCISES),
        },
        "form_classification": {},
    }
    for ex, b in per_ex.items():
        emb_list = None
        if data_dir is not None and (data_dir / "video_emb_cache").exists():
            emb_paths = [data_dir / "video_emb_cache" / f"{c}.npz" for c in b["clip_ids"]]
            if all(p.exists() for p in emb_paths):
                emb_list = np.stack([np.load(p)["emb"] for p in emb_paths])
        entry = {
            "X_seq": np.stack(b["seqs"]),
            "X_tab": np.stack(b["tabs"]),
            "y": np.asarray(b["labels"], dtype=int),
            "splits": np.asarray(b["splits"]),
            "groups": np.asarray(b["groups"]),
            "clip_ids": np.asarray(b["clip_ids"]),
            "views": np.asarray(b["views"]),
            "feature_names": b["names"],
            "seq_feature_names": list(EXERCISE_SIGNALS[ex]) + ["erp1_angle", "erp1_dist", "erp2_angle", "erp2_dist"],
        }
        if emb_list is not None:
            entry["X_emb"] = emb_list
        data["form_classification"][ex] = entry
    return data


def generate_eda_plots(assessed_df: pd.DataFrame, data: dict, out_dirs: list[Path]) -> dict:
    """Generate comprehensive EDA plots and return summary statistics."""
    plt.style.use("ggplot")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Exercise & Form Class Distribution
    ct = pd.crosstab(assessed_df["exercise"], assessed_df["label"])
    ct.plot(kind="bar", ax=axes[0, 0], color=["#10b981", "#f43f5e"], edgecolor="none")
    axes[0, 0].set_title("Class Distribution Across Exercises (Good vs Incorrect)")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Clips")
    axes[0, 0].tick_params(axis="x", rotation=15)

    # 2. Pose Coverage by Exercise & Camera View
    cov = assessed_df.groupby(["exercise", "view"])["pose_coverage"].mean().unstack()
    cov.plot(kind="bar", ax=axes[0, 1], color=["#38bdf8", "#818cf8", "#f59e0b"], edgecolor="none")
    axes[0, 1].set_title("Mean Pose Frame Coverage by Exercise & Camera View")
    axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_ylabel("Usable Frame Ratio")
    axes[0, 1].tick_params(axis="x", rotation=15)

    # 3. Stratified Train / Val / Test Split Distribution
    sp = pd.crosstab(assessed_df["exercise"], assessed_df["split"])[["train", "validation", "test"]]
    sp.plot(kind="bar", stacked=True, ax=axes[1, 0], color=["#0ea5e9", "#a855f7", "#14b8a6"])
    axes[1, 0].set_title("Stratified Train / Validation / Test Split (70 / 15 / 15)")
    axes[1, 0].set_ylabel("Clips")
    axes[1, 0].tick_params(axis="x", rotation=15)

    # 4. Representative ERP Trajectory: Good vs Incorrect Squat/Push-Up
    ax4 = axes[1, 1]
    ex_demo = "bodyweight-squat" if "bodyweight-squat" in data["form_classification"] else EXERCISES[0]
    b = data["form_classification"][ex_demo]
    good_idx = np.where(b["y"] == 0)[0][0]
    bad_idx = np.where(b["y"] == 1)[0][0]
    x_grid = np.linspace(0, 100, SEQ_LEN)
    ax4.plot(x_grid, b["X_seq"][good_idx, :, -4], label="Good Form (Δφ Angle)", color="#10b981", lw=2)
    ax4.plot(x_grid, b["X_seq"][bad_idx, :, -4], label="Incorrect Form (Δφ Angle)", color="#f43f5e", lw=2, ls="--")
    ax4.set_title(f"Extended Relative Phase Waveform ({ex_demo})")
    ax4.set_xlabel("Normalized Clip Progress (%)")
    ax4.set_ylabel("sin(Δφ Angle)")
    ax4.legend()

    plt.tight_layout()
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "eda_overview.png", dpi=150)
    plt.close(fig)

    missing_summary = {}
    for ex, b in data["form_classification"].items():
        nan_frac = float(np.isnan(b["X_tab"]).mean())
        missing_summary[ex] = round(nan_frac, 4)

    return {
        "total_clips_downloaded": int(len(assessed_df)),
        "assessed_clips": int(assessed_df["assessed"].sum()),
        "overall_pose_coverage": round(float(assessed_df["pose_coverage"].mean()), 4),
        "class_counts": assessed_df.groupby(["exercise", "label"]).size().unstack(fill_value=0).to_dict(),
        "split_counts": assessed_df.groupby(["exercise", "split"]).size().unstack(fill_value=0).to_dict(),
        "view_counts": assessed_df.groupby(["exercise", "view"]).size().unstack(fill_value=0).to_dict(),
        "missing_feature_fraction": missing_summary,
    }


if __name__ == "__main__":
    import joblib

    data_dir = ML_DIR / "data"
    pose_model = ML_DIR / "saved_models" / "pose_landmarker_full.task"
    pose_manifest = data_dir / "pose_manifest.csv"
    if pose_manifest.exists():
        df_pose = pd.read_csv(pose_manifest)
    else:
        df_pose = extract_and_cache_poses(data_dir / "downloaded_clips_manifest.csv", pose_model, data_dir / "pose_cache")
    df_split = assign_stratified_splits(df_pose)
    df_split.to_csv(data_dir / "stratified_dataset.csv", index=False)
    ds = build_feature_datasets(df_split, data_dir=data_dir)
    joblib.dump(ds, ML_DIR / "saved_models" / "prepared_datasets.joblib")
    eda = generate_eda_plots(df_split, ds, [ML_DIR / "saved_models" / "plots", BACKEND_DIR.parent / "docs" / "figures"])
    print("EDA Summary:", json.dumps(eda, indent=2))
