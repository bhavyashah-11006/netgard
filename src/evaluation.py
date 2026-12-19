"""Model evaluation metrics, confusion matrices, ROC-AUC, and anomaly diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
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


def compute_false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Compute FPR = FP / (FP + TN) for binary classification."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape != (2, 2):
        return None
    tn, fp, _, _ = cm.ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def evaluate_binary_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    train_time_sec: float | None = None,
    predict_time_sec: float | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary classification evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc: float | None = None
    roc_points: dict[str, list[float]] | None = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            y_prob_arr = np.asarray(y_prob, dtype=float)
            roc_auc = float(roc_auc_score(y_true, y_prob_arr))
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob_arr)
            # Downsample curve points to keep evaluation_metrics.json compact
            if len(fpr_arr) > 200:
                idx = np.linspace(0, len(fpr_arr) - 1, 200, dtype=int)
                fpr_arr = fpr_arr[idx]
                tpr_arr = tpr_arr[idx]
            roc_points = {
                "fpr": [round(float(x), 5) for x in fpr_arr],
                "tpr": [round(float(x), 5) for x in tpr_arr],
            }
        except ValueError:
            roc_auc = None

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Malicious"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "task": "binary",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "roc_curve": roc_points,
        "confusion_matrix": cm.tolist(),
        "labels": ["Normal", "Malicious"],
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report_dict,
        "train_time_sec": round(float(train_time_sec), 4) if train_time_sec is not None else None,
        "predict_time_sec": round(float(predict_time_sec), 4) if predict_time_sec is not None else None,
        "support": int(len(y_true)),
    }


def evaluate_multiclass_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    y_prob: np.ndarray | None = None,
    train_time_sec: float | None = None,
    predict_time_sec: float | None = None,
) -> dict[str, Any]:
    """Compute multiclass metrics with macro and weighted averages."""
    y_true_arr = np.asarray(y_true, dtype=str)
    y_pred_arr = np.asarray(y_pred, dtype=str)
    ordered_classes = [str(c) for c in classes]

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=ordered_classes)

    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=ordered_classes,
        output_dict=True,
        zero_division=0,
    )

    roc_auc_ovr: float | None = None
    if y_prob is not None and len(ordered_classes) > 2:
        present_labels = set(np.unique(y_true_arr).tolist())
        # Compute macro OvR ROC-AUC only if all model classes appear in test set
        if present_labels == set(ordered_classes):
            try:
                roc_auc_ovr = float(
                    roc_auc_score(
                        y_true_arr,
                        np.asarray(y_prob, dtype=float),
                        multi_class="ovr",
                        average="weighted",
                        labels=ordered_classes,
                    )
                )
            except ValueError:
                roc_auc_ovr = None

    return {
        "model_name": model_name,
        "task": "multiclass",
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 6),
        "precision_macro": round(
            float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 6
        ),
        "f1_macro": round(
            float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 6
        ),
        "precision_weighted": round(
            float(precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 6
        ),
        "recall_weighted": round(
            float(recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 6
        ),
        "f1_weighted": round(
            float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 6
        ),
        "roc_auc_weighted_ovr": round(roc_auc_ovr, 6) if roc_auc_ovr is not None else None,
        "confusion_matrix": cm.tolist(),
        "labels": ordered_classes,
        "classification_report": report_dict,
        "train_time_sec": round(float(train_time_sec), 4) if train_time_sec is not None else None,
        "predict_time_sec": round(float(predict_time_sec), 4) if predict_time_sec is not None else None,
        "support": int(len(y_true_arr)),
    }


def evaluate_isolation_forest(
    raw_predictions: np.ndarray,
    anomaly_scores: np.ndarray,
    y_true_binary: np.ndarray | None = None,
    train_time_sec: float | None = None,
    predict_time_sec: float | None = None,
) -> dict[str, Any]:
    """Summarize Isolation Forest unsupervised outputs.

    Note: Isolation Forest predicts -1 (anomalous) and +1 (inlier).
    We map -1 -> 1 (flagged anomaly) and +1 -> 0 (inlier) strictly for reporting
    and optional post-hoc comparison against ground-truth labels. Labels are NEVER
    used during Isolation Forest training.
    """
    preds = np.asarray(raw_predictions, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)
    flagged = (preds == -1).astype(int)
    anomaly_count = int(flagged.sum())
    inlier_count = int((flagged == 0).sum())
    total = int(len(flagged))

    result: dict[str, Any] = {
        "model_name": "Isolation Forest",
        "task": "unsupervised_anomaly_detection",
        "total_records": total,
        "flagged_anomalies": anomaly_count,
        "normal_inliers": inlier_count,
        "anomaly_rate_pct": round(float(anomaly_count / total * 100.0), 3) if total else 0.0,
        "score_summary": {
            "min": round(float(np.min(scores)), 6) if total else 0.0,
            "mean": round(float(np.mean(scores)), 6) if total else 0.0,
            "median": round(float(np.median(scores)), 6) if total else 0.0,
            "max": round(float(np.max(scores)), 6) if total else 0.0,
            "std": round(float(np.std(scores)), 6) if total else 0.0,
        },
        "train_time_sec": round(float(train_time_sec), 4) if train_time_sec is not None else None,
        "predict_time_sec": round(float(predict_time_sec), 4) if predict_time_sec is not None else None,
        "note": (
            "Isolation Forest was trained strictly WITHOUT attack labels. "
            "Anomalies indicate statistical outliers in traffic feature space, "
            "not confirmed malicious attacks."
        ),
    }

    if y_true_binary is not None:
        y_true = np.asarray(y_true_binary, dtype=int)
        cm = confusion_matrix(y_true, flagged, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        # Higher anomaly_score (negated decision_function) -> more anomalous
        roc_auc: float | None = None
        if len(np.unique(y_true)) == 2:
            try:
                roc_auc = float(roc_auc_score(y_true, scores))
            except ValueError:
                roc_auc = None

        result["post_hoc_comparison_with_labels"] = {
            "accuracy": round(float(accuracy_score(y_true, flagged)), 6),
            "precision": round(float(precision_score(y_true, flagged, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, flagged, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_true, flagged, zero_division=0)), 6),
            "false_positive_rate": round(fpr, 6),
            "roc_auc_from_anomaly_score": round(roc_auc, 6) if roc_auc is not None else None,
            "confusion_matrix": cm.tolist(),
            "labels": ["Normal (0)", "Attack (1)"],
            "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "caveat": (
                "Post-hoc reference metrics compare unsupervised outliers against test labels "
                "for academic analysis only. Unsupervised outliers do not equal confirmed attacks."
            ),
        }

    return result
