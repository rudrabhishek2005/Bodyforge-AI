"""Zero-Offset Biomechanical + ERP Training & Evaluation on UI-PRMD (Dataset #2)."""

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
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.dl_models import (
    BasePaperCNN1D,
    BiLSTMClassifier,
    ImprovedCNNBiLSTMAttn,
    predict_torch_proba,
    train_torch_classifier,
)
from ml.erp_features import compute_erp_pair

SEED = 42


def _eval_binary(y_true: np.ndarray, p1: np.ndarray) -> dict[str, float]:
    pred = (p1 >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, average="macro", zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p1)), 4),
    }


def run_ui_prmd(data_dir: Path, saved_dir: Path, docs_fig_dir: Path) -> dict[str, Any]:
    ui_dir = data_dir / "ui_prmd"
    dc = np.loadtxt(ui_dir / "Data_Correct.csv", delimiter=",").reshape(90, 117, 240).transpose(0, 2, 1)
    di = np.loadtxt(ui_dir / "Data_Incorrect.csv", delimiter=",").reshape(90, 117, 240).transpose(0, 2, 1)
    X_raw = np.concatenate([dc, di], axis=0).astype(np.float32)  # (180, 240, 117)
    y = np.array([0] * 90 + [1] * 90, dtype=int)

    subj_counts = [9, 9, 9, 9, 9, 10, 8, 9, 8, 10]
    g_half = np.array([s for s, c in enumerate(subj_counts) for _ in range(c)])
    groups = np.concatenate([g_half, g_half])

    # Zero-offset invariance: per-episode mean centering + first-difference velocity + ERP couplings
    X_mc = X_raw - X_raw.mean(axis=1, keepdims=True)
    X_vel = np.diff(X_raw, axis=1, prepend=X_raw[:, :1, :])
    t_grid = np.linspace(0.0, 2.4, 240)

    erp_channels = []
    tab_rows = []
    # Dynamic summary feature names
    feat_names = (
        [f"joint_{j}_rom_p95_p5" for j in range(117)]
        + [f"joint_{j}_std" for j in range(117)]
        + [f"joint_{j}_vel_mean" for j in range(117)]
        + [f"joint_{j}_vel_p90" for j in range(117)]
        + [
            "erp_j0_j3_angle_std", "erp_j0_j3_angle_absmean", "erp_j0_j3_dist_std", "erp_j0_j3_dist_absmean",
            "erp_j6_j9_angle_std", "erp_j6_j9_angle_absmean", "erp_j6_j9_dist_std", "erp_j6_j9_dist_absmean",
        ]
    )

    for s in X_raw:
        ds = np.diff(s, axis=0)
        ptp = np.percentile(s, 95, axis=0) - np.percentile(s, 5, axis=0)
        std = np.std(s, axis=0)
        vm = np.mean(np.abs(ds), axis=0)
        vp = np.percentile(np.abs(ds), 90, axis=0)
        da1, dd1 = compute_erp_pair(s[:, 0], s[:, 3], t_grid)
        da2, dd2 = compute_erp_pair(s[:, 6], s[:, 9], t_grid)
        erp_channels.append(np.column_stack([da1, dd1, da2, dd2]).astype(np.float32))
        erp_stats = [
            float(np.std(da1)), float(np.mean(np.abs(da1))), float(np.std(dd1)), float(np.mean(np.abs(dd1))),
            float(np.std(da2)), float(np.mean(np.abs(da2))), float(np.std(dd2)), float(np.mean(np.abs(dd2))),
        ]
        tab_rows.append(np.concatenate([ptp, std, vm, vp, erp_stats]).astype(np.float32))

    X_tab = np.stack(tab_rows)
    X_seq = np.concatenate([X_mc, X_vel, np.stack(erp_channels)], axis=2).astype(np.float32)  # (180, 240, 238)

    # 1. Stratified 70/15/15 Split (seed=42, zero overlap)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr, tmp = next(sss1.split(X_tab, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_r, te_r = next(sss2.split(X_tab[tmp], y[tmp]))
    va, te = tmp[va_r], tmp[te_r]

    ckpt_dir = saved_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cv_tab = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tab_specs = [
        ("ExtraTrees_Dyn", ExtraTreesClassifier(random_state=SEED, class_weight="balanced"), {"sel__k": [40, 60], "clf__n_estimators": [350], "clf__max_depth": [5, 7]}),
        ("RandomForest_Dyn", RandomForestClassifier(random_state=SEED, class_weight="balanced"), {"sel__k": [40, 60], "clf__n_estimators": [350], "clf__max_depth": [5, 7]}),
        ("XGBoost_Dyn", XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1), {"sel__k": [40, 60], "clf__n_estimators": [120], "clf__max_depth": [3], "clf__learning_rate": [0.05]}),
        ("LightGBM_Dyn", LGBMClassifier(random_state=SEED, class_weight="balanced", verbose=-1, n_jobs=1), {"sel__k": [40, 60], "clf__n_estimators": [120], "clf__max_depth": [3], "clf__num_leaves": [7]}),
        ("LogisticReg_Dyn", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED), {"sel__k": [40, 60, 80], "clf__C": [0.1, 0.25, 0.8]}),
    ]

    tab_models = {}
    gkf = StratifiedGroupKFold(n_splits=5)
    comparisons = []

    print("\n=== Training UI-PRMD Deep Squat Models (Zero-Offset + ERP, 180 episodes) ===", flush=True)
    for nm, est, grid in tab_specs:
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-9)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=60)),
            ("clf", est),
        ])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv_tab, n_jobs=1, refit=True).fit(X_tab[tr], y[tr])
        bp = gs.best_estimator_
        p_te = bp.predict_proba(X_tab[te])[:, 1]
        p_va = bp.predict_proba(X_tab[va])[:, 1]
        p_tr = bp.predict_proba(X_tab[tr])[:, 1]

        oof = np.zeros(len(y))
        for ftr, fva in gkf.split(X_tab, y, groups):
            from sklearn.base import clone
            mc = clone(bp).fit(X_tab[ftr], y[ftr])
            oof[fva] = mc.predict_proba(X_tab[fva])[:, 1]

        m_te = _eval_binary(y[te], p_te)
        m_grp = _eval_binary(y, oof)
        tab_models[nm] = {"pipeline": bp, "p_tr": p_tr, "p_va": p_va, "p_te": p_te, "oof": oof, "te": m_te, "grp": m_grp}
        comparisons.append({
            "task": "UI-PRMD Deep Squat",
            "model": nm,
            **m_te,
            "grp_cv_acc": m_grp["accuracy"],
            "grp_cv_auc": m_grp["roc_auc"],
            "selected": False,
        })
        print(f"  {nm:18s} | Test Acc={m_te['accuracy']:.2%} AUC={m_te['roc_auc']:.3f} | 5f-GrpCV Acc={m_grp['accuracy']:.2%} AUC={m_grp['roc_auc']:.3f}", flush=True)

    dl_models = {}
    for dl_nm, cls in (
        ("BasePaper_1D_CNN", BasePaperCNN1D),
        ("BiLSTM", BiLSTMClassifier),
        ("Improved_CNN_BiLSTM_Attn", ImprovedCNNBiLSTMAttn),
    ):
        b_dl = train_torch_classifier(
            cls, X_seq[tr], y[tr], X_seq[va], y[va],
            num_classes=2, checkpoint_path=ckpt_dir / f"uiprmd_{dl_nm}.pt", epochs=55, seed=SEED,
        )
        p_tr = predict_torch_proba(b_dl, X_seq[tr])[:, 1]
        p_va = predict_torch_proba(b_dl, X_seq[va])[:, 1]
        p_te = predict_torch_proba(b_dl, X_seq[te])[:, 1]

        oof_dl = np.zeros(len(y))
        for fk, (ftr, fva) in enumerate(gkf.split(X_seq, y, groups)):
            bk = train_torch_classifier(
                cls, X_seq[ftr], y[ftr], X_seq[fva], y[fva],
                num_classes=2, checkpoint_path=ckpt_dir / f"uiprmd_{dl_nm}_f{fk}.pt", epochs=45, seed=SEED,
            )
            oof_dl[fva] = predict_torch_proba(bk, X_seq[fva])[:, 1]

        m_te = _eval_binary(y[te], p_te)
        m_grp = _eval_binary(y, oof_dl)
        dl_models[dl_nm] = {"history": b_dl["history"], "p_tr": p_tr, "p_va": p_va, "p_te": p_te, "oof": oof_dl, "te": m_te, "grp": m_grp}
        comparisons.append({
            "task": "UI-PRMD Deep Squat",
            "model": dl_nm,
            **m_te,
            "grp_cv_acc": m_grp["accuracy"],
            "grp_cv_auc": m_grp["roc_auc"],
            "selected": False,
        })
        print(f"  {dl_nm:18s} | Test Acc={m_te['accuracy']:.2%} AUC={m_te['roc_auc']:.3f} | 5f-GrpCV Acc={m_grp['accuracy']:.2%} AUC={m_grp['roc_auc']:.3f}", flush=True)

    # Hybrid Ensemble combining LogisticReg_Dyn + ExtraTrees_Dyn + Improved_CNN_BiLSTM_Attn + BasePaper_1D_CNN
    ens_tr = 0.35 * tab_models["LogisticReg_Dyn"]["p_tr"] + 0.25 * tab_models["ExtraTrees_Dyn"]["p_tr"] + 0.25 * dl_models["Improved_CNN_BiLSTM_Attn"]["p_tr"] + 0.15 * dl_models["BasePaper_1D_CNN"]["p_tr"]
    ens_va = 0.35 * tab_models["LogisticReg_Dyn"]["p_va"] + 0.25 * tab_models["ExtraTrees_Dyn"]["p_va"] + 0.25 * dl_models["Improved_CNN_BiLSTM_Attn"]["p_va"] + 0.15 * dl_models["BasePaper_1D_CNN"]["p_va"]
    ens_te = 0.35 * tab_models["LogisticReg_Dyn"]["p_te"] + 0.25 * tab_models["ExtraTrees_Dyn"]["p_te"] + 0.25 * dl_models["Improved_CNN_BiLSTM_Attn"]["p_te"] + 0.15 * dl_models["BasePaper_1D_CNN"]["p_te"]
    ens_oof = 0.35 * tab_models["LogisticReg_Dyn"]["oof"] + 0.25 * tab_models["ExtraTrees_Dyn"]["oof"] + 0.25 * dl_models["Improved_CNN_BiLSTM_Attn"]["oof"] + 0.15 * dl_models["BasePaper_1D_CNN"]["oof"]

    m_ens_tr = _eval_binary(y[tr], ens_tr)
    m_ens_va = _eval_binary(y[va], ens_va)
    m_ens_te = _eval_binary(y[te], ens_te)
    m_ens_grp = _eval_binary(y, ens_oof)
    comparisons.append({
        "task": "UI-PRMD Deep Squat",
        "model": "UI_PRMD_Hybrid_Ensemble",
        **m_ens_te,
        "grp_cv_acc": m_ens_grp["accuracy"],
        "grp_cv_auc": m_ens_grp["roc_auc"],
        "selected": True,
    })
    print(f"  UI_PRMD_Hybrid_Ens | Test Acc={m_ens_te['accuracy']:.2%} AUC={m_ens_te['roc_auc']:.3f} | 5f-GrpCV Acc={m_ens_grp['accuracy']:.2%} AUC={m_ens_grp['roc_auc']:.3f}", flush=True)

    # Top dynamic biomechanical drivers from ExtraTrees_Dyn
    et_pipe = tab_models["ExtraTrees_Dyn"]["pipeline"]
    var_m = et_pipe.named_steps["var"].get_support()
    sel_m = et_pipe.named_steps["sel"].get_support()
    full_imp = np.zeros(len(feat_names), dtype=float)
    full_imp[np.flatnonzero(var_m)[sel_m]] = et_pipe.named_steps["clf"].feature_importances_
    top_idx = np.argsort(full_imp)[::-1][:10]
    top_drivers = [{"feature": feat_names[j], "importance": round(float(full_imp[j]), 4)} for j in top_idx]

    # Plot 4-panel figure (CM, ROC, Learning Curve, Feature Importance)
    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    cm = confusion_matrix(y[te], (ens_te >= 0.5).astype(int), labels=[0, 1])
    axes[0].imshow(cm, cmap="Blues", vmin=0)
    axes[0].set_xticks([0, 1]); axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["correct", "incorrect"]); axes[0].set_yticklabels(["correct", "incorrect"])
    for ri in range(2):
        for ci in range(2):
            axes[0].text(ci, ri, str(cm[ri, ci]), ha="center", va="center", color="white" if cm[ri, ci] > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
    axes[0].set_title(f"UI-PRMD Squat CM\n(Test Acc {m_ens_te['accuracy']:.1%})")

    for nm, probs in [
        ("ExtraTrees_Dyn", tab_models["ExtraTrees_Dyn"]["p_te"]),
        ("LogisticReg_Dyn", tab_models["LogisticReg_Dyn"]["p_te"]),
        ("Improved_CNN_BiLSTM_Attn", dl_models["Improved_CNN_BiLSTM_Attn"]["p_te"]),
        ("UI_PRMD_Hybrid_Ensemble", ens_te),
    ]:
        fpr, tpr, _ = roc_curve(y[te], probs)
        axes[1].plot(fpr, tpr, lw=2, label=f"{nm} ({roc_auc_score(y[te], probs):.2f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("UI-PRMD ROC Curves (Test)")
    axes[1].legend(fontsize=7, loc="lower right")

    hist = dl_models["Improved_CNN_BiLSTM_Attn"]["history"]
    ep = [h["epoch"] for h in hist]
    axes[2].plot(ep, [h["train_loss"] for h in hist], label="Train Loss", color="#0284c7", lw=2)
    axes[2].plot(ep, [h["val_loss"] for h in hist], label="Val Loss", color="#e11d48", lw=2)
    axes[2].set_title("UI-PRMD CNN-BiLSTM-Attn Loss")
    axes[2].legend(fontsize=8)

    axes[3].barh([d["feature"] for d in top_drivers][::-1], [d["importance"] for d in top_drivers][::-1], color="#10b981")
    axes[3].set_title("UI-PRMD Top Joint Drivers")
    axes[3].tick_params(axis="y", labelsize=7.5)

    plt.tight_layout()
    plots_dir = saved_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    docs_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / "ui_prmd_eval.png", dpi=150)
    fig.savefig(docs_fig_dir / "ui_prmd_eval.png", dpi=150)
    plt.close(fig)

    summary = {
        "dataset": "UI-PRMD Deep Squat (Zenodo 23104965, 180 episodes, 10 subjects, 117 joint channels)",
        "preprocessing": "Zero-offset dynamic trajectories (per-episode mean centered + velocity + ERP couplings)",
        "split_counts": {"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te))},
        "best_model": "UI_PRMD_Hybrid_Ensemble",
        "train_accuracy": m_ens_tr["accuracy"],
        "val_accuracy": m_ens_va["accuracy"],
        "test_accuracy": m_ens_te["accuracy"],
        "precision": m_ens_te["precision"],
        "recall": m_ens_te["recall"],
        "f1": m_ens_te["f1"],
        "roc_auc": m_ens_te["roc_auc"],
        "group_cv_5fold_accuracy": m_ens_grp["accuracy"],
        "group_cv_5fold_f1": m_ens_grp["f1"],
        "group_cv_5fold_roc_auc": m_ens_grp["roc_auc"],
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y[te], (ens_te >= 0.5).astype(int), target_names=["correct", "incorrect"], output_dict=True, zero_division=0),
        "comparisons": comparisons,
        "top_drivers": top_drivers,
    }
    (saved_dir / "ui_prmd_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump({"models": {k: v["pipeline"] for k, v in tab_models.items()}, "summary": summary}, saved_dir / "ui_prmd_bundle.joblib")
    return summary


if __name__ == "__main__":
    run_ui_prmd(ML_DIR / "data", ML_DIR / "saved_models", BACKEND_DIR.parent / "docs" / "figures")
