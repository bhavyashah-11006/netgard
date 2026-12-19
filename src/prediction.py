"""Model loading, compatibility validation, and inference service for NetGuard AI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DT_BINARY_PATH,
    DT_MULTICLASS_PATH,
    ISO_FOREST_PATH,
    METADATA_PATH,
    METRICS_JSON_PATH,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    PIPELINE_VERSION,
    PREPROCESSOR_PATH,
    RF_BINARY_PATH,
    RF_MULTICLASS_PATH,
)
from src.data_loader import normalize_column_names
from src.preprocessing import NetGuardPreprocessor, validate_upload_schema


@dataclass
class ModelBundle:
    """Loaded NetGuard AI artifacts with compatibility status."""

    preprocessor: NetGuardPreprocessor | None = None
    models: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_ready(self) -> bool:
        return self.preprocessor is not None and len(self.models) > 0

    @property
    def available_model_keys(self) -> list[str]:
        return list(self.models.keys())

    def display_name(self, key: str) -> str:
        return MODEL_DISPLAY_NAMES.get(key, key)


def check_artifacts_exist(models_dir: Path = MODELS_DIR) -> dict[str, bool]:
    """Check presence of all expected trained model artifacts."""
    return {
        "preprocessor": (models_dir / PREPROCESSOR_PATH.name).is_file(),
        "random_forest_binary": (models_dir / RF_BINARY_PATH.name).is_file(),
        "decision_tree_binary": (models_dir / DT_BINARY_PATH.name).is_file(),
        "random_forest_multiclass": (models_dir / RF_MULTICLASS_PATH.name).is_file(),
        "decision_tree_multiclass": (models_dir / DT_MULTICLASS_PATH.name).is_file(),
        "isolation_forest": (models_dir / ISO_FOREST_PATH.name).is_file(),
        "metadata": (models_dir / METADATA_PATH.name).is_file(),
    }


def load_model_bundle(
    models_dir: Path = MODELS_DIR,
    metrics_path: Path = METRICS_JSON_PATH,
) -> ModelBundle:
    """Load saved preprocessor, trained models, metadata, and evaluation metrics."""
    bundle = ModelBundle()
    prep_path = models_dir / PREPROCESSOR_PATH.name
    meta_path = models_dir / METADATA_PATH.name

    if not prep_path.is_file():
        bundle.warnings.append(
            "Preprocessing pipeline not found. Run `python train_model.py` after placing "
            "the UNSW-NB15 training and testing CSV files."
        )
        return bundle

    try:
        preprocessor = joblib.load(prep_path)
        if not hasattr(preprocessor, "transform") or not hasattr(preprocessor, "required_features"):
            bundle.warnings.append("Loaded preprocessor artifact is incompatible or corrupted.")
            return bundle
        bundle.preprocessor = preprocessor
    except Exception as exc:  # pragma: no cover - defensive load error
        bundle.warnings.append(f"Failed to load preprocessor: {exc}")
        return bundle

    if meta_path.is_file():
        try:
            bundle.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            saved_ver = bundle.metadata.get("pipeline_version")
            if saved_ver and saved_ver != PIPELINE_VERSION:
                bundle.warnings.append(
                    f"Model version mismatch (saved={saved_ver}, app={PIPELINE_VERSION}). "
                    "Consider retraining with `python train_model.py`."
                )
        except Exception as exc:
            bundle.warnings.append(f"Could not parse model metadata: {exc}")

    model_file_map = {
        "random_forest_binary": models_dir / RF_BINARY_PATH.name,
        "decision_tree_binary": models_dir / DT_BINARY_PATH.name,
        "random_forest_multiclass": models_dir / RF_MULTICLASS_PATH.name,
        "decision_tree_multiclass": models_dir / DT_MULTICLASS_PATH.name,
        "isolation_forest": models_dir / ISO_FOREST_PATH.name,
    }
    for key, path in model_file_map.items():
        if path.is_file():
            try:
                bundle.models[key] = joblib.load(path)
            except Exception as exc:
                bundle.warnings.append(f"Failed to load model '{key}': {exc}")

    if metrics_path.is_file():
        try:
            bundle.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            bundle.warnings.append(f"Could not parse evaluation metrics: {exc}")

    return bundle


def predict_traffic(
    df: pd.DataFrame,
    bundle: ModelBundle,
    model_key: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run validation and inference on uploaded traffic records.

    Returns:
        (results_df, summary_dict)
    """
    if not bundle.is_ready or bundle.preprocessor is None:
        raise RuntimeError(
            "Trained models are not loaded. Place UNSW-NB15 datasets in dataset/ and "
            "run `python train_model.py`."
        )
    if model_key not in bundle.models:
        raise ValueError(
            f"Requested model '{model_key}' is unavailable. "
            f"Available: {bundle.available_model_keys}"
        )

    normalized = normalize_column_names(df)
    validation = validate_upload_schema(normalized, bundle.preprocessor.required_features)
    if not validation["is_valid"]:
        missing = validation["missing_features"]
        preview = ", ".join(missing[:10])
        more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise ValueError(
            f"Uploaded CSV is missing {len(missing)} required feature column(s): {preview}{more}"
        )

    X = bundle.preprocessor.transform(normalized)
    model = bundle.models[model_key]

    # Build record identifier column (preserve `id` if present, else 1-based index)
    if "id" in normalized.columns:
        record_ids = normalized["id"].values
    else:
        record_ids = np.arange(1, len(normalized) + 1)

    results = pd.DataFrame({"record_id": record_ids})

    # Attach helpful context traffic columns if available (kept non-mutated)
    for ctx_col in ("proto", "service", "state", "dur", "sbytes", "dbytes", "spkts", "dpkts", "rate"):
        if ctx_col in normalized.columns:
            results[ctx_col] = normalized[ctx_col].values

    if model_key == "isolation_forest":
        raw_preds = model.predict(X)
        # Higher anomaly_score means more unusual / outlier
        anomaly_scores = -model.decision_function(X)
        is_anomaly = raw_preds == -1

        results["predicted_class"] = np.where(is_anomaly, "Anomalous Outlier", "Normal Inlier")
        results["is_malicious_flag"] = is_anomaly.astype(int)
        results["prediction_confidence"] = np.nan
        results["anomaly_score"] = np.round(anomaly_scores.astype(float), 5)
        results["prediction_status"] = np.where(
            is_anomaly, "Review: Statistical Anomaly", "Normal Pattern"
        )
        results["attack_category_pred"] = np.where(is_anomaly, "Unclassified Anomaly", "Normal")

        summary = {
            "model_key": model_key,
            "model_name": bundle.display_name(model_key),
            "model_type": "unsupervised",
            "total_records": int(len(results)),
            "normal_count": int((~is_anomaly).sum()),
            "malicious_count": int(is_anomaly.sum()),
            "anomaly_percentage": round(float(is_anomaly.mean() * 100.0), 2) if len(results) else 0.0,
            "top_attack_category": "Unclassified Anomaly" if is_anomaly.any() else "Normal",
            "note": (
                "Unsupervised anomaly flags indicate unusual feature combinations, "
                "NOT confirmed security incidents."
            ),
        }
        return results, summary

    # Supervised models (binary or multiclass)
    preds = model.predict(X)
    has_proba = hasattr(model, "predict_proba")
    confidences = np.full(len(results), np.nan)
    if has_proba:
        probs = model.predict_proba(X)
        confidences = np.max(probs, axis=1)

    # Also compute optional Isolation Forest anomaly score alongside supervised prediction
    iso_scores = np.full(len(results), np.nan)
    if "isolation_forest" in bundle.models:
        try:
            iso_scores = -bundle.models["isolation_forest"].decision_function(X)
        except Exception:
            pass

    if "multiclass" in model_key:
        pred_labels = np.asarray(preds, dtype=str)
        is_malicious = np.array([lbl.lower() != "normal" for lbl in pred_labels], dtype=bool)
        results["predicted_class"] = pred_labels
        results["attack_category_pred"] = pred_labels
        results["is_malicious_flag"] = is_malicious.astype(int)
        results["prediction_confidence"] = np.round(confidences, 4)
        results["anomaly_score"] = np.round(iso_scores, 5)
        results["prediction_status"] = np.where(
            is_malicious, "Flagged: Potential Attack", "Normal Traffic"
        )

        malicious_cats = pd.Series(pred_labels[is_malicious])
        top_cat = str(malicious_cats.value_counts().index[0]) if not malicious_cats.empty else "None"
    else:
        pred_int = np.asarray(preds, dtype=int)
        is_malicious = pred_int == 1
        results["predicted_class"] = np.where(is_malicious, "Malicious / Attack", "Normal")
        results["attack_category_pred"] = np.where(is_malicious, "Potential Attack", "Normal")
        results["is_malicious_flag"] = pred_int
        results["prediction_confidence"] = np.round(confidences, 4)
        results["anomaly_score"] = np.round(iso_scores, 5)
        results["prediction_status"] = np.where(
            is_malicious, "Flagged: Potential Attack", "Normal Traffic"
        )
        top_cat = "Potential Attack (Binary)" if is_malicious.any() else "None"

    summary = {
        "model_key": model_key,
        "model_name": bundle.display_name(model_key),
        "model_type": "multiclass" if "multiclass" in model_key else "binary",
        "total_records": int(len(results)),
        "normal_count": int((~is_malicious).sum()),
        "malicious_count": int(is_malicious.sum()),
        "anomaly_percentage": round(float(is_malicious.mean() * 100.0), 2) if len(results) else 0.0,
        "top_attack_category": top_cat,
        "note": (
            "ML predictions indicate estimated traffic classes based on learned patterns "
            "and do NOT constitute confirmed security incidents."
        ),
    }
    return results, summary


def predictions_to_csv_bytes(results_df: pd.DataFrame) -> bytes:
    """Serialize prediction results DataFrame to UTF-8 CSV bytes for download."""
    return results_df.to_csv(index=False).encode("utf-8")
