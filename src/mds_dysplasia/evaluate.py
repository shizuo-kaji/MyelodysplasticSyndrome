"""Evaluation metrics and ROC analysis matching Mori et al. (Scientific Reports, 2020)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .labels import LABEL_SPECS, resolve_target_index


def discrepancy_penalty(y_true: np.ndarray, y_pred_continuous: np.ndarray) -> float:
    """Weighted grade-discrepancy penalty used during model selection.

    Penalties by absolute difference: >0.5 -> 1 pt, >1.5 -> 3 pts (1+2), >2.5 -> 10 pts (1+2+7).
    """
    diff = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred_continuous, dtype=np.float64))
    total = (
        7.0 * np.sum(diff > 2.5)
        + 2.0 * np.sum(diff > 1.5)
        + 1.0 * np.sum(diff > 0.5)
    )
    return float(total / max(1, len(diff)))


def binary_classification_metrics(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute sensitivity, specificity, PPV, NPV, accuracy, F1, confusion matrix, and ROC-AUC."""
    yt = np.asarray(y_true_bin, dtype=bool)
    yp = np.asarray(y_pred_bin, dtype=bool)

    tp = int(np.sum(yt & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    total = len(yt)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    accuracy = (tp + tn) / total if total > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    auc: float | None = None
    if y_score is not None and len(np.unique(yt)) == 2:
        auc = float(roc_auc_score(yt.astype(int), np.asarray(y_score, dtype=np.float64)))

    return {
        "n_samples": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "accuracy": float(accuracy),
        "f1": float(f1),
        "roc_auc": auc,
    }


def evaluate_predictions(
    pred_df: pd.DataFrame,
    target: str | int = "DG",
    roc_plot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate per-cell predictions using both DG1-3 and clinical DG2-3 criteria from Paper 1."""
    target_idx = resolve_target_index(target)
    spec = LABEL_SPECS[target_idx]

    # Support both new column names and legacy result CSV headers
    true_col = next(
        (c for c in (f"true_{spec.code}", f"true_{spec.abbrev}", "true_grade", f"true {spec.code}") if c in pred_df.columns),
        None,
    )
    score_col = next(
        (c for c in (f"pred_score_{spec.code}", "gated_score", f"pred {spec.code}", f"max {spec.code}") if c in pred_df.columns),
        None,
    )
    if true_col is None or score_col is None:
        raise ValueError(
            f"Prediction table must contain true and predicted columns for {spec.code}/{spec.abbrev}; "
            f"found columns: {list(pred_df.columns)}"
        )

    y_true = np.rint(pred_df[true_col].to_numpy(dtype=np.float64)).astype(int)
    y_score = pred_df[score_col].to_numpy(dtype=np.float64)
    y_grade_pred = np.clip(np.rint(y_score), 0, int(round(spec.output_scale))).astype(int)

    grade_labels = list(range(int(round(spec.output_scale)) + 1))
    cm_4x4 = confusion_matrix(y_true, y_grade_pred, labels=grade_labels).tolist()

    # 1. DG1-3 positive vs DG0 negative (primary evaluation in Mori et al., 2020)
    dg13_metrics = binary_classification_metrics(
        y_true_bin=(y_true >= 1),
        y_pred_bin=(y_score > 0.5),
        y_score=y_score,
    )

    # 2. Clinical DG2-3 evaluation excluding cells with true label == 1
    #    Predictions in grade 1 are divided into 0 (< 1.0) or >=2 (>= 1.0) per paper Section "Results".
    keep_dg23 = y_true != 1
    if np.any(keep_dg23):
        yt_23 = y_true[keep_dg23] >= 2
        ys_23 = y_score[keep_dg23]
        yp_23 = ys_23 >= 1.0
        dg23_metrics = binary_classification_metrics(yt_23, yp_23, y_score=ys_23)
    else:
        dg23_metrics = None

    severe_diff_mask = np.abs(y_true - y_grade_pred) >= 2
    summary: dict[str, Any] = {
        "target_code": spec.code,
        "target_abbrev": spec.abbrev,
        "target_name": spec.name,
        "grade_confusion_matrix": cm_4x4,
        "penalty_score": discrepancy_penalty(y_true, y_score),
        "severe_discrepancy_count": int(np.sum(severe_diff_mask)),
        "severe_discrepancy_rate": float(np.mean(severe_diff_mask)) if len(y_true) > 0 else 0.0,
        "dg1_3_positive": dg13_metrics,
        "dg2_3_excluding_dg1": dg23_metrics,
    }

    if roc_plot_path is not None and len(np.unique(y_true >= 1)) == 2:
        out_plot = Path(roc_plot_path)
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        fpr, tpr, _ = roc_curve((y_true >= 1).astype(int), y_score)
        fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
        auc_val = dg13_metrics["roc_auc"]
        ax.plot(fpr, tpr, lw=2, label=f"{spec.abbrev}1-3 (AUC = {auc_val:.3f})")
        if dg23_metrics is not None and dg23_metrics["roc_auc"] is not None:
            fpr2, tpr2, _ = roc_curve((y_true[keep_dg23] >= 2).astype(int), y_score[keep_dg23])
            ax.plot(fpr2, tpr2, lw=2, linestyle="--", label=f"{spec.abbrev}2-3 excl. {spec.abbrev}1 (AUC = {dg23_metrics['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title(f"ROC Curve: {spec.name} ({spec.abbrev})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_plot)
        plt.close(fig)

    return summary
