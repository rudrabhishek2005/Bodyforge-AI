"""Run the complete ML pipeline: Pose Extraction -> EDA -> Training -> Evaluation & Explainability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.data_pipeline import (
    assign_stratified_splits,
    build_feature_datasets,
    extract_and_cache_poses,
    generate_eda_plots,
)
from ml.evaluate import evaluate_all
from ml.train import train_all


def main() -> None:
    data_dir = ML_DIR / "data"
    saved_dir = ML_DIR / "saved_models"
    docs_fig_dir = BACKEND_DIR.parent / "docs" / "figures"
    pose_model = saved_dir / "pose_landmarker_full.task"

    print("Step 1/4: Extracting & caching BlazePose landmarks...", flush=True)
    df_pose = extract_and_cache_poses(data_dir / "downloaded_clips_manifest.csv", pose_model, data_dir / "pose_cache")

    print("Step 2/4: Creating stratified 70/15/15 splits & EDA plots...", flush=True)
    df_split = assign_stratified_splits(df_pose)
    df_split.to_csv(data_dir / "stratified_dataset.csv", index=False)
    ds = build_feature_datasets(df_split)
    eda = generate_eda_plots(df_split, ds, [saved_dir / "plots", docs_fig_dir])
    (saved_dir / "eda_summary.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")

    print("Step 3/4: Training 7 model families (DL + Tabular + Ensemble)...", flush=True)
    train_all(ds, saved_dir)

    print("Step 4/4: Evaluating on held-out test set & generating SHAP/ROC/CM plots...", flush=True)
    evaluate_all(saved_dir, docs_fig_dir)


if __name__ == "__main__":
    main()
