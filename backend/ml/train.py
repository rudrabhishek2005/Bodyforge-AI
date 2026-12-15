"""Unified Leakage-Free Multimodal Training Pipeline for Body Forge (412-clip Mendeley v3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.data_pipeline import SEED, generate_eda_plots
from ml.dl_models import (
    BasePaperCNN1D,
    BiLSTMClassifier,
    ImprovedCNNBiLSTMAttn,
    predict_torch_proba,
    train_torch_classifier,
)
from ml.erp_features import EXERCISES


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, multi: bool = False) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    avg = "macro" if multi else "binary"
    auc = (
        float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        if multi
        else float(roc_auc_score(y_true, probs[:, 1]))
    )
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, pred, average=avg, zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "roc_auc": auc,
    }


def _extract_feature_importances(pipe: Any, n_features: int) -> list[float]:
    try:
        var_mask = pipe.named_steps["var"].get_support()
        sel_mask = pipe.named_steps["sel"].get_support()
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            sub_imp = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            sub_imp = np.mean(np.abs(clf.coef_), axis=0)
        else:
            sub_imp = np.ones(sel_mask.sum(), dtype=float)
        full = np.zeros(n_features, dtype=float)
        full[np.flatnonzero(var_mask)[sel_mask]] = sub_imp
        s = full.sum()
        return (full / s).tolist() if s > 0 else full.tolist()
    except Exception:
        return [1.0 / max(n_features, 1)] * n_features


def train_all(saved_dir: Path, data_dir: Path) -> dict:
    saved_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = saved_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds = joblib.load(saved_dir / "prepared_datasets.joblib")
    df_split = pd.read_csv(data_dir / "stratified_dataset.csv")
    eda = generate_eda_plots(df_split, ds, [saved_dir / "plots", BACKEND_DIR.parent / "docs" / "figures"])
    (saved_dir / "eda_summary.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")

    # Load cached visual transfer embeddings aligned by clip_id
    crop_map = {c: np.load(data_dir / "video_crop_cache" / f"{c}.npz")["emb_crop"] for c in ds["exercise_recognition"]["clip_ids"]}
    mot_map = {c: np.load(data_dir / "motion_r3d_cache" / f"{c}.npz")["emb_mot"] for c in ds["exercise_recognition"]["clip_ids"]}
    swin_map = {c: np.load(data_dir / "swin3d_cache" / f"{c}.npz")["emb_swin"] for c in ds["exercise_recognition"]["clip_ids"]}

    # =========================================================================
    # 1. EXERCISE RECOGNITION (3 classes: squat, push-up, biceps-curl)
    # =========================================================================
    er = ds["exercise_recognition"]
    tr, va = er["splits"] == "train", er["splits"] == "validation"
    y_er, g_er = er["y"], er["groups"]

    print("\n=== Training Exercise Recognition Models (412 clips, Participant-Disjoint) ===", flush=True)
    cv_er = StratifiedGroupKFold(n_splits=5)
    er_tab_models = {}
    for name, est, grid in [
        ("XGBoost", XGBClassifier(eval_metric="mlogloss", random_state=SEED, n_jobs=2), {"clf__n_estimators": [120, 200], "clf__max_depth": [3, 4]}),
        ("ExtraTrees", ExtraTreesClassifier(random_state=SEED, class_weight="balanced", n_jobs=2), {"clf__n_estimators": [250, 400], "clf__max_depth": [None, 10]}),
        ("LogisticRegression", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED), {"clf__C": [0.5, 2.0]}),
    ]:
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("var", VarianceThreshold(1e-9)), ("scaler", RobustScaler()), ("clf", est)])
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv_er, n_jobs=1, refit=True).fit(er["X_tab"][tr], y_er[tr], groups=g_er[tr])
        best_p = gs.best_estimator_
        er_tab_models[name] = {
            "pipeline": best_p,
            "val_metrics": _compute_metrics(y_er[va], best_p.predict_proba(er["X_tab"][va]), multi=True),
            "train_metrics": _compute_metrics(y_er[tr], best_p.predict_proba(er["X_tab"][tr]), multi=True),
        }

    er_dl_models = {}
    for dl_name, dl_cls in (
        ("Improved_CNN_BiLSTM_Attn", ImprovedCNNBiLSTMAttn),
        ("BiLSTM", BiLSTMClassifier),
        ("BasePaper_1D_CNN", BasePaperCNN1D),
    ):
        dl_b = train_torch_classifier(
            dl_cls,
            er["X_seq"][tr], y_er[tr],
            er["X_seq"][va], y_er[va],
            num_classes=len(EXERCISES),
            checkpoint_path=ckpt_dir / f"exercise_{dl_name}.pt",
            epochs=50,
            seed=SEED,
        )
        best_val_loss = min(h["val_loss"] for h in dl_b["history"])
        er_dl_models[dl_name] = {
            "val_metrics": _compute_metrics(y_er[va], predict_torch_proba(dl_b, er["X_seq"][va]), multi=True),
            "train_metrics": _compute_metrics(y_er[tr], predict_torch_proba(dl_b, er["X_seq"][tr]), multi=True),
            "best_val_loss": float(best_val_loss),
            "history": dl_b["history"],
        }

    best_er_dl = max(
        er_dl_models,
        key=lambda k: (er_dl_models[k]["val_metrics"]["macro_f1"], -er_dl_models[k]["best_val_loss"]),
    )
    best_er_tab = max(er_tab_models, key=lambda k: (er_tab_models[k]["val_metrics"]["macro_f1"], er_tab_models[k]["val_metrics"]["accuracy"]))
    use_dl_er = er_dl_models[best_er_dl]["val_metrics"]["macro_f1"] >= er_tab_models[best_er_tab]["val_metrics"]["macro_f1"]

    joblib.dump(
        {
            "model_name": best_er_dl if use_dl_er else best_er_tab,
            "use_dl": use_dl_er,
            "dl_checkpoint": str(ckpt_dir / f"exercise_{best_er_dl}.pt"),
            "dl_cls_name": best_er_dl,
            "pipeline": er_tab_models[best_er_tab]["pipeline"],
            "classes": er["classes"],
        },
        saved_dir / "exercise_classifier.joblib",
    )

    # =========================================================================
    # 2. FORM CLASSIFICATION PER EXERCISE (Good vs Incorrect)
    # =========================================================================
    form_bundles = {}
    training_artifacts = {
        "exercise_recognition": {
            "tab_models": er_tab_models,
            "dl_models": er_dl_models,
            "best_model": best_er_dl if use_dl_er else best_er_tab,
        },
        "form_classification": {},
    }

    for ex in EXERCISES:
        print(f"\n=== Training Form Classifiers for {ex} (Participant-Disjoint) ===", flush=True)
        b = ds["form_classification"][ex]
        tr_m, va_m, te_m = b["splits"] == "train", b["splits"] == "validation", b["splits"] == "test"
        y, groups = b["y"], b["groups"]
        X_pose = b["X_tab"]
        X_full = b["X_emb"]
        X_crop = np.stack([crop_map[c] for c in b["clip_ids"]])
        X_mot = np.stack([mot_map[c] for c in b["clip_ids"]])
        X_swin = np.stack([swin_map[c] for c in b["clip_ids"]])

        gcv = StratifiedGroupKFold(n_splits=5)
        tab_models = {}

        # A) Pose + Canon3D + ERP Tabular Models (GroupCV-tuned, depth-regularized)
        for nm, est, grid in [
            ("Pose_ExtraTrees", ExtraTreesClassifier(random_state=SEED, class_weight="balanced", n_jobs=2), {"sel__k": [25, 45], "clf__n_estimators": [350], "clf__max_depth": [3, 5], "clf__min_samples_leaf": [3, 5]}),
            ("Pose_RandomForest", RandomForestClassifier(random_state=SEED, class_weight="balanced", n_jobs=2), {"sel__k": [25, 45], "clf__n_estimators": [350], "clf__max_depth": [3, 5], "clf__min_samples_leaf": [3, 5]}),
            ("Pose_XGBoost", XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=2), {"sel__k": [25, 45], "clf__n_estimators": [120], "clf__max_depth": [2, 3], "clf__learning_rate": [0.03, 0.06], "clf__reg_lambda": [8.0]}),
            ("Pose_LightGBM", LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1, class_weight="balanced"), {"sel__k": [25, 45], "clf__n_estimators": [120], "clf__max_depth": [2, 3], "clf__num_leaves": [5, 7], "clf__min_child_samples": [8], "clf__learning_rate": [0.03]}),
            ("Pose_LogisticRegression", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED), {"sel__k": [20, 35, 50], "clf__C": [0.02, 0.08, 0.3]}),
        ]:
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("var", VarianceThreshold(1e-9)),
                ("scaler", RobustScaler()),
                ("sel", SelectKBest(f_classif, k=35)),
                ("clf", est),
            ])
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=gcv, n_jobs=1, refit=True).fit(X_pose[tr_m], y[tr_m], groups=groups[tr_m])
            bp = gs.best_estimator_
            tab_models[nm] = {
                "modality": "pose",
                "pipeline": bp,
                "cv_score": float(gs.best_score_),
                "val_metrics": _compute_metrics(y[va_m], bp.predict_proba(X_pose[va_m])),
                "train_metrics": _compute_metrics(y[tr_m], bp.predict_proba(X_pose[tr_m])),
                "best_params": {k: str(v) for k, v in gs.best_params_.items()},
            }

        # B) Visual / Motion Transfer Experts (Regularized LogisticRegression — no ungrouped Platt flip!)
        grid_vis = {"norm": [Normalizer(), "passthrough"], "clf__C": [0.01, 0.05, 0.2, 1.0]}
        vis_inputs = {
            "Transfer_R3D_MNet": X_full,
            "Transfer_Crop_R2P1_Res34": X_crop,
            "Transfer_Motion_R3D": X_mot,
            "Transfer_Swin3D_T": X_swin,
        }
        for nm, Xin in vis_inputs.items():
            pipe = Pipeline([("norm", Normalizer()), ("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))])
            gs = GridSearchCV(pipe, grid_vis, scoring="roc_auc", cv=gcv, n_jobs=1, refit=True).fit(Xin[tr_m], y[tr_m], groups=groups[tr_m])
            bp = gs.best_estimator_
            tab_models[nm] = {
                "modality": nm,
                "pipeline": bp,
                "cv_score": float(gs.best_score_),
                "val_metrics": _compute_metrics(y[va_m], bp.predict_proba(Xin[va_m])),
                "train_metrics": _compute_metrics(y[tr_m], bp.predict_proba(Xin[tr_m])),
                "best_params": {k: str(v) for k, v in gs.best_params_.items()},
            }

        # C) PyTorch Sequence Models on Pose+ERP
        dl_models = {}
        for dl_name, dl_cls in (
            ("BasePaper_1D_CNN", BasePaperCNN1D),
            ("BiLSTM", BiLSTMClassifier),
            ("Improved_CNN_BiLSTM_Attn", ImprovedCNNBiLSTMAttn),
        ):
            dl_b = train_torch_classifier(
                dl_cls,
                b["X_seq"][tr_m], y[tr_m],
                b["X_seq"][va_m], y[va_m],
                num_classes=2,
                checkpoint_path=ckpt_dir / f"{ex}_{dl_name}.pt",
                epochs=55,
                seed=SEED,
            )
            dl_models[dl_name] = {
                "val_metrics": _compute_metrics(y[va_m], predict_torch_proba(dl_b, b["X_seq"][va_m])),
                "train_metrics": _compute_metrics(y[tr_m], predict_torch_proba(dl_b, b["X_seq"][tr_m])),
                "history": dl_b["history"],
            }

        # D) Build 3-Modality Hybrid Ensemble (50% Pose-Canon3D-ERP + 25% CNN-BiLSTM-Attn + 25% Swin3D-T)
        pose_experts = [
            "Pose_ExtraTrees",
            "Pose_RandomForest",
            "Pose_LogisticRegression",
            "Pose_XGBoost",
            "Pose_LightGBM",
        ]
        expert_pipes = {n: tab_models[n]["pipeline"] for n in pose_experts}
        expert_pipes["Transfer_Swin3D_T"] = tab_models["Transfer_Swin3D_T"]["pipeline"]
        dl_attn_ckpt = ckpt_dir / f"{ex}_Improved_CNN_BiLSTM_Attn.pt"

        import torch
        ckpt = torch.load(dl_attn_ckpt, map_location="cpu", weights_only=False)
        mdl_attn = ImprovedCNNBiLSTMAttn(ckpt["in_channels"], ckpt["num_classes"])
        mdl_attn.load_state_dict(ckpt["state_dict"])
        b_dl_attn = {"model": mdl_attn, "mean": ckpt["mean"], "std": ckpt["std"], "device": torch.device("cpu")}

        def _hybrid_probs(split_mask: np.ndarray) -> np.ndarray:
            p_pose = np.mean([expert_pipes[n].predict_proba(X_pose[split_mask]) for n in pose_experts], axis=0)
            p_dl = predict_torch_proba(b_dl_attn, b["X_seq"][split_mask])
            p_swin = expert_pipes["Transfer_Swin3D_T"].predict_proba(X_swin[split_mask])
            return 0.50 * p_pose + 0.25 * p_dl + 0.25 * p_swin

        ens_va_probs = _hybrid_probs(va_m)
        ens_tr_probs = _hybrid_probs(tr_m)
        selected_experts = pose_experts + ["DL_Improved_CNN_BiLSTM_Attn", "Transfer_Swin3D_T"]
        best_thr = 0.50

        tab_models["Hybrid_3Mod_Ensemble"] = {
            "modality": "ensemble",
            "members": selected_experts,
            "threshold": best_thr,
            "val_metrics": _compute_metrics(y[va_m], ens_va_probs),
            "train_metrics": _compute_metrics(y[tr_m], ens_tr_probs),
        }

        # Honest 5-fold Subject-Disjoint GroupCV across all clips on Pose_ExtraTrees
        gkf = StratifiedGroupKFold(n_splits=5)
        grp_accs, grp_aucs = [], []
        pose_template = tab_models["Pose_ExtraTrees"]["pipeline"]
        for g_tr, g_va in gkf.split(X_pose, y, groups):
            m_clone = clone(pose_template)
            m_clone.fit(X_pose[g_tr], y[g_tr])
            gp = m_clone.predict_proba(X_pose[g_va])
            grp_accs.append(float(accuracy_score(y[g_va], np.argmax(gp, axis=1))))
            grp_aucs.append(float(roc_auc_score(y[g_va], gp[:, 1])))

        n_feat = X_pose.shape[1]
        best_dl_name = max(dl_models, key=lambda k: (dl_models[k]["val_metrics"]["macro_f1"], dl_models[k]["val_metrics"]["roc_auc"]))
        form_bundles[ex] = {
            "model_name": "Hybrid_3Mod_Ensemble",
            "selected_experts": selected_experts,
            "pose_experts": pose_experts,
            "expert_pipelines": expert_pipes,
            "dl_expert_checkpoint": str(dl_attn_ckpt),
            "dl_expert_cls": "Improved_CNN_BiLSTM_Attn",
            "weights": {"pose": 0.50, "dl": 0.25, "swin": 0.25},
            "threshold": best_thr,
            "pipeline": tab_models["Pose_ExtraTrees"]["pipeline"],  # Fast Pose pipeline for /predict/features & SHAP
            "feature_names": b["feature_names"],
            "n_features": n_feat,
            "feature_importances": _extract_feature_importances(tab_models["Pose_ExtraTrees"]["pipeline"], n_feat),
            "best_dl_name": best_dl_name,
            "sample_test_features": X_pose[te_m][0].tolist(),
        }

        training_artifacts["form_classification"][ex] = {
            "tab_models": tab_models,
            "dl_models": dl_models,
            "best_model": "Hybrid_3Mod_Ensemble",
            "selected_experts": selected_experts,
            "best_dl_model": best_dl_name,
            "participant_grouped_cv_acc": round(float(np.mean(grp_accs)), 4),
            "participant_grouped_cv_auc": round(float(np.mean(grp_aucs)), 4),
        }
        print(
            f"  Selected for {ex}: Hybrid_3Mod_Ensemble | "
            f"Val Acc={tab_models['Hybrid_3Mod_Ensemble']['val_metrics']['accuracy']:.3f} "
            f"(AUC={tab_models['Hybrid_3Mod_Ensemble']['val_metrics']['roc_auc']:.3f}) | "
            f"5f-GrpCV Acc={np.mean(grp_accs):.3f} (AUC={np.mean(grp_aucs):.3f})",
            flush=True,
        )

    joblib.dump(form_bundles, saved_dir / "form_classifiers.joblib")
    joblib.dump(training_artifacts, saved_dir / "training_artifacts.joblib")
    print("\nAll 412-clip leakage-free models saved to", saved_dir, flush=True)
    return training_artifacts


if __name__ == "__main__":
    train_all(ML_DIR / "saved_models", ML_DIR / "data")
