"""Biomechanical Feature Engineering, Multi-Model Training, SHAP & Evaluation for Exercise-Correction MediaPipe Datasets."""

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
import shap
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
SEED = 42


class PoseMLP(nn.Module):
    """Regularized tabular neural network for MediaPipe biomechanical pose assessment."""

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _ang2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u = a - b
    v = c - b
    denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8
    cos = np.clip(np.sum(u * v, axis=1) / denom, -1.0, 1.0)
    return np.arccos(cos) / np.pi


def _tilt2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = a - b
    n = np.linalg.norm(v, axis=1) + 1e-8
    return np.arccos(np.clip(np.abs(v[:, 1]) / n, 0.0, 1.0)) / np.pi


def _extract_biomech(df: pd.DataFrame, ex: str) -> tuple[np.ndarray, list[str]]:
    raw = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    cols = list(df.columns[1:])

    def pt(name: str) -> np.ndarray:
        return df[[f"{name}_x", f"{name}_y", f"{name}_z"]].to_numpy(dtype=np.float64)

    def pt2(name: str) -> np.ndarray:
        return df[[f"{name}_x", f"{name}_y"]].to_numpy(dtype=np.float64)

    extra, enames = [], []
    if ex == "bicep":
        l_sh, r_sh = pt("left_shoulder"), pt("right_shoulder")
        l_el, r_el = pt("left_elbow"), pt("right_elbow")
        l_wr, r_wr = pt("left_wrist"), pt("right_wrist")
        l_hp, r_hp = pt("left_hip"), pt("right_hip")
        mid_sh = 0.5 * (l_sh[:, :2] + r_sh[:, :2])
        mid_hp = 0.5 * (l_hp[:, :2] + r_hp[:, :2])
        torso_len = np.linalg.norm(mid_sh - mid_hp, axis=1) + 1e-4
        extra = [
            _ang2d(l_sh, l_el, l_wr),
            _ang2d(r_sh, r_el, r_wr),
            _ang2d(l_hp, l_sh, l_el),
            _ang2d(r_hp, r_sh, r_el),
            _tilt2d(mid_sh, mid_hp),
            _tilt2d(l_el[:, :2], l_sh[:, :2]),
            _tilt2d(r_el[:, :2], r_sh[:, :2]),
            np.linalg.norm(l_el[:, :2] - l_hp[:, :2], axis=1) / torso_len,
            np.linalg.norm(r_el[:, :2] - r_hp[:, :2], axis=1) / torso_len,
            (pt2("nose")[:, 0] - mid_hp[:, 0]) / torso_len,
        ]
        enames = [
            "left_elbow_angle", "right_elbow_angle", "left_shoulder_angle", "right_shoulder_angle",
            "torso_lean_tilt", "left_upper_arm_tilt", "right_upper_arm_tilt",
            "left_elbow_hip_dist", "right_elbow_hip_dist", "nose_hip_horiz_offset",
        ]
    elif ex == "plank":
        l_sh, r_sh = pt("left_shoulder"), pt("right_shoulder")
        l_el, r_el = pt("left_elbow"), pt("right_elbow")
        l_hp, r_hp = pt("left_hip"), pt("right_hip")
        l_kn, r_kn = pt("left_knee"), pt("right_knee")
        l_ak, r_ak = pt("left_ankle"), pt("right_ankle")
        mid_sh = 0.5 * (l_sh[:, :2] + r_sh[:, :2])
        mid_hp = 0.5 * (l_hp[:, :2] + r_hp[:, :2])
        mid_ak = 0.5 * (l_ak[:, :2] + r_ak[:, :2])
        body_v = mid_ak - mid_sh
        hip_v = mid_hp - mid_sh
        blen2 = np.sum(body_v ** 2, axis=1) + 1e-6
        hip_sag = (body_v[:, 0] * hip_v[:, 1] - body_v[:, 1] * hip_v[:, 0]) / blen2
        extra = [
            _ang2d(l_sh, l_hp, l_ak),
            _ang2d(r_sh, r_hp, r_ak),
            _ang2d(l_hp, l_kn, l_ak),
            _ang2d(r_hp, r_kn, r_ak),
            _ang2d(l_el, l_sh, l_hp),
            _ang2d(r_el, r_sh, r_hp),
            hip_sag,
            np.abs(hip_sag),
            _tilt2d(mid_sh, mid_hp),
            _tilt2d(mid_hp, mid_ak),
        ]
        enames = [
            "left_body_line_angle", "right_body_line_angle", "left_knee_angle", "right_knee_angle",
            "left_shldr_hip_angle", "right_shldr_hip_angle", "signed_hip_sag_offset", "abs_hip_sag_offset",
            "upper_torso_tilt", "lower_body_tilt",
        ]
    else:  # lunge
        l_hp, r_hp = pt("left_hip"), pt("right_hip")
        l_kn, r_kn = pt("left_knee"), pt("right_knee")
        l_ak, r_ak = pt("left_ankle"), pt("right_ankle")
        l_sh, r_sh = pt("left_shoulder"), pt("right_shoulder")
        mid_sh = 0.5 * (l_sh[:, :2] + r_sh[:, :2])
        mid_hp = 0.5 * (l_hp[:, :2] + r_hp[:, :2])
        tlen = np.linalg.norm(mid_sh - mid_hp, axis=1) + 1e-4
        extra = [
            _ang2d(l_hp, l_kn, l_ak),
            _ang2d(r_hp, r_kn, r_ak),
            _ang2d(l_sh, l_hp, l_kn),
            _ang2d(r_sh, r_hp, r_kn),
            (l_kn[:, 0] - l_ak[:, 0]) / tlen,
            (r_kn[:, 0] - r_ak[:, 0]) / tlen,
            np.abs(l_kn[:, 0] - l_ak[:, 0]) / tlen,
            np.abs(r_kn[:, 0] - r_ak[:, 0]) / tlen,
            _tilt2d(mid_sh, mid_hp),
        ]
        enames = [
            "left_knee_angle", "right_knee_angle", "left_hip_angle", "right_hip_angle",
            "left_knee_over_ankle_x", "right_knee_over_ankle_x",
            "abs_left_knee_over_ankle", "abs_right_knee_over_ankle", "torso_upright_tilt",
        ]

    ex_arr = np.column_stack(extra).astype(np.float32)
    X = np.hstack([raw, ex_arr])
    X[~np.isfinite(X)] = 0.0
    return X, cols + enames


def _train_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray, num_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(X_tr)
    xt = torch.tensor(sc.transform(X_tr), dtype=torch.float32)
    xv = torch.tensor(sc.transform(X_va), dtype=torch.float32, device=device)
    xte = torch.tensor(sc.transform(X_te), dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr, dtype=torch.long)
    yv = torch.tensor(y_va, dtype=torch.long, device=device)

    loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True)
    model = PoseMLP(X_tr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    loss_fn = nn.CrossEntropyLoss()

    best_loss, best_state, patience = float("inf"), None, 0
    history = []
    for ep in range(1, 26):
        model.train()
        tot_l = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            l = loss_fn(model(bx), by)
            l.backward()
            opt.step()
            tot_l += float(l.item()) * len(bx)
        sched.step()

        model.eval()
        with torch.no_grad():
            lv = float(loss_fn(model(xv), yv).item())
        history.append({"epoch": ep, "train_loss": round(tot_l / len(X_tr), 4), "val_loss": round(lv, 4)})
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 6:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_tr = torch.softmax(model(xt.to(device)), dim=1).cpu().numpy()
        p_va = torch.softmax(model(xv), dim=1).cpu().numpy()
        p_te = torch.softmax(model(xte), dim=1).cpu().numpy()
    return p_tr, p_va, p_te, history


def run_exercise_correction(data_dir: Path, saved_dir: Path, docs_fig_dir: Path) -> dict[str, Any]:
    ec_root = data_dir / "exercise_correction"
    specs = [
        ("bicep", "MediaPipe Biceps Curl Form", {"C": 0, "L": 1}, ["correct", "lean_back_error"]),
        ("plank", "MediaPipe Plank Core Form", {"C": 0, "H": 1, "L": 2}, ["correct", "high_back", "low_back"]),
        ("lunge", "MediaPipe Lunge Form", {"C": 0, "L": 1}, ["correct", "knee_over_toe"]),
    ]

    results: dict[str, Any] = {}
    all_comparisons: list[dict[str, Any]] = []
    plots_dir = saved_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    docs_fig_dir.mkdir(parents=True, exist_ok=True)

    for key, task_label, label_map, cls_names in specs:
        df_tr = pd.read_csv(ec_root / key / "train.csv")
        df_te = pd.read_csv(ec_root / key / "test.csv")
        X_full_tr, feat_names = _extract_biomech(df_tr, key)
        y_full_tr = df_tr.iloc[:, 0].map(label_map).to_numpy(dtype=int)
        X_te, _ = _extract_biomech(df_te, key)
        y_te = df_te.iloc[:, 0].map(label_map).to_numpy(dtype=int)

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
        tr_idx, va_idx = next(sss.split(X_full_tr, y_full_tr))
        X_tr, y_tr = X_full_tr[tr_idx], y_full_tr[tr_idx]
        X_va, y_va = X_full_tr[va_idx], y_full_tr[va_idx]
        multi = len(cls_names) > 2

        print(f"\n=== Training {task_label} (Train={len(X_tr)}, Val={len(X_va)}, Test={len(X_te)}) ===", flush=True)
        models_out: dict[str, Any] = {}
        probs_va_map, probs_te_map, probs_tr_map = {}, {}, {}

        for m_nm, clf in [
            ("ExtraTrees", ExtraTreesClassifier(350, max_depth=16, random_state=SEED, class_weight="balanced", n_jobs=4)),
            ("RandomForest", RandomForestClassifier(350, max_depth=16, random_state=SEED, class_weight="balanced", n_jobs=4)),
            ("XGBoost", XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.06, random_state=SEED, eval_metric="mlogloss" if multi else "logloss", n_jobs=4)),
            ("LightGBM", LGBMClassifier(n_estimators=250, max_depth=6, num_leaves=31, learning_rate=0.06, random_state=SEED, class_weight="balanced", verbose=-1, n_jobs=4)),
            ("LogisticRegression", LogisticRegression(C=2.0, max_iter=1500, class_weight="balanced", random_state=SEED)),
        ]:
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)]).fit(X_tr, y_tr)
            probs_tr_map[m_nm] = pipe.predict_proba(X_tr)
            probs_va_map[m_nm] = pipe.predict_proba(X_va)
            probs_te_map[m_nm] = pipe.predict_proba(X_te)
            models_out[m_nm] = pipe

        p_mlp_tr, p_mlp_va, p_mlp_te, mlp_hist = _train_mlp(X_tr, y_tr, X_va, y_va, X_te, len(cls_names))
        probs_tr_map["PyTorch_PoseMLP"] = p_mlp_tr
        probs_va_map["PyTorch_PoseMLP"] = p_mlp_va
        probs_te_map["PyTorch_PoseMLP"] = p_mlp_te

        # Select Top-3 validated ensemble strictly on Validation F1 + Accuracy
        ranked = sorted(
            probs_va_map.keys(),
            key=lambda k: (f1_score(y_va, np.argmax(probs_va_map[k], axis=1), average="macro"), accuracy_score(y_va, np.argmax(probs_va_map[k], axis=1))),
            reverse=True,
        )
        top3 = ranked[:3]
        probs_tr_map["Biomech_Top3_Ensemble"] = np.mean([probs_tr_map[k] for k in top3], axis=0)
        probs_va_map["Biomech_Top3_Ensemble"] = np.mean([probs_va_map[k] for k in top3], axis=0)
        probs_te_map["Biomech_Top3_Ensemble"] = np.mean([probs_te_map[k] for k in top3], axis=0)

        best_name = max(
            probs_va_map.keys(),
            key=lambda k: (accuracy_score(y_va, np.argmax(probs_va_map[k], axis=1)), f1_score(y_va, np.argmax(probs_va_map[k], axis=1), average="macro")),
        )
        # Prefer Biomech_Top3_Ensemble on exact validation tie
        if best_name != "Biomech_Top3_Ensemble":
            acc_b = accuracy_score(y_va, np.argmax(probs_va_map[best_name], axis=1))
            acc_e = accuracy_score(y_va, np.argmax(probs_va_map["Biomech_Top3_Ensemble"], axis=1))
            if abs(acc_e - acc_b) <= 0.002:
                best_name = "Biomech_Top3_Ensemble"

        for m_nm, pr in probs_te_map.items():
            pred = np.argmax(pr, axis=1)
            auc = roc_auc_score(y_te, pr, multi_class="ovr", average="macro") if multi else roc_auc_score(y_te, pr[:, 1])
            row = {
                "task": task_label,
                "model": m_nm,
                "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "precision": round(float(precision_score(y_te, pred, average="macro", zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, pred, average="macro", zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
                "roc_auc": round(float(auc), 4),
                "selected": m_nm == best_name,
            }
            all_comparisons.append(row)
            print(f"  {m_nm:22s}: Test Acc={row['accuracy']:.2%} | F1={row['f1']:.4f} | AUC={row['roc_auc']:.4f}{' ★' if row['selected'] else ''}", flush=True)

        # SHAP explainability on ExtraTrees
        et = models_out["ExtraTrees"]
        idx_s = np.random.RandomState(SEED).choice(len(X_te), min(200, len(X_te)), replace=False)
        sv = shap.TreeExplainer(et.named_steps["clf"]).shap_values(et.named_steps["scaler"].transform(X_te[idx_s]))
        if isinstance(sv, list):
            mean_abs = np.mean([np.mean(np.abs(s), axis=0) for s in sv], axis=0)
        elif sv.ndim == 3:
            mean_abs = np.mean(np.abs(sv), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(sv), axis=0)
        mean_abs = mean_abs / max(float(mean_abs.sum()), 1e-8)
        top_idx = np.argsort(mean_abs)[::-1][:10]
        top_drivers = [{"feature": feat_names[j], "importance": round(float(mean_abs[j]), 4)} for j in top_idx]

        # Plot 4-panel figure
        best_te_pr = probs_te_map[best_name]
        best_te_pred = np.argmax(best_te_pr, axis=1)
        cm = confusion_matrix(y_te, best_te_pred, labels=list(range(len(cls_names))))

        plt.style.use("ggplot")
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
        axes[0].imshow(cm, cmap="Blues", vmin=0)
        axes[0].set_xticks(range(len(cls_names))); axes[0].set_yticks(range(len(cls_names)))
        axes[0].set_xticklabels(cls_names, fontsize=8); axes[0].set_yticklabels(cls_names, fontsize=8)
        for ri in range(len(cls_names)):
            for ci in range(len(cls_names)):
                axes[0].text(ci, ri, str(cm[ri, ci]), ha="center", va="center", color="white" if cm[ri, ci] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
        axes[0].set_title(f"{task_label}\n({best_name} | {accuracy_score(y_te, best_te_pred):.1%})")

        for rnm in ("ExtraTrees", "RandomForest", "XGBoost", "PyTorch_PoseMLP", best_name):
            pr = probs_te_map[rnm]
            if not multi:
                fpr, tpr, _ = roc_curve(y_te, pr[:, 1])
                axes[1].plot(fpr, tpr, lw=2, label=f"{rnm} ({roc_auc_score(y_te, pr[:, 1]):.3f})")
            else:
                fpr, tpr, _ = roc_curve((y_te == 0).astype(int), pr[:, 0])
                axes[1].plot(fpr, tpr, lw=2, label=f"{rnm} ({roc_auc_score(y_te, pr, multi_class='ovr', average='macro'):.3f})")
        axes[1].plot([0, 1], [0, 1], "k--", lw=1)
        axes[1].set_title("ROC Curves (Test)")
        axes[1].legend(fontsize=7, loc="lower right")

        ep = [h["epoch"] for h in mlp_hist]
        axes[2].plot(ep, [h["train_loss"] for h in mlp_hist], label="Train Loss", color="#0284c7", lw=2)
        axes[2].plot(ep, [h["val_loss"] for h in mlp_hist], label="Val Loss", color="#e11d48", lw=2)
        axes[2].set_title("PyTorch PoseMLP Loss")
        axes[2].legend(fontsize=8)

        axes[3].barh([d["feature"] for d in top_drivers][::-1], [d["importance"] for d in top_drivers][::-1], color="#10b981")
        axes[3].set_title("SHAP Top Features")
        axes[3].tick_params(axis="y", labelsize=7.5)

        plt.tight_layout()
        fname = f"ec_{key}_eval.png"
        fig.savefig(plots_dir / fname, dpi=150)
        fig.savefig(docs_fig_dir / fname, dpi=150)
        plt.close(fig)

        sel_row = [r for r in all_comparisons if r["task"] == task_label and r["selected"]][0]
        results[key] = {
            "task": task_label,
            "best_model": best_name,
            "top3_members": top3,
            "class_names": cls_names,
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
            "test_samples": int(len(X_te)),
            "train_accuracy": round(float(accuracy_score(y_tr, np.argmax(probs_tr_map[best_name], axis=1))), 4),
            "val_accuracy": round(float(accuracy_score(y_va, np.argmax(probs_va_map[best_name], axis=1))), 4),
            "test_accuracy": sel_row["accuracy"],
            "precision": sel_row["precision"],
            "recall": sel_row["recall"],
            "f1": sel_row["f1"],
            "roc_auc": sel_row["roc_auc"],
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(y_te, best_te_pred, target_names=cls_names, output_dict=True, zero_division=0),
            "top_drivers": top_drivers,
            "plot_file": fname,
        }
        joblib.dump(
            {"models": models_out, "top3": top3, "feat_names": feat_names, "label_map": label_map, "cls_names": cls_names},
            saved_dir / f"ec_{key}_bundle.joblib",
        )

    out_payload = {"tasks": results, "comparisons": all_comparisons}
    (saved_dir / "exercise_correction_metrics.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


if __name__ == "__main__":
    run_exercise_correction(ML_DIR / "data", ML_DIR / "saved_models", BACKEND_DIR.parent / "docs" / "figures")
