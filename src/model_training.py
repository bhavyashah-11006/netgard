"""Training pipeline for Random Forest, Decision Tree, and Isolation Forest models."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DT_BINARY_PATH,
    DT_MULTICLASS_PATH,
    ISO_FOREST_PATH,
    METADATA_PATH,
    METRICS_JSON_PATH,
    MODELS_DIR,
    PIPELINE_VERSION,
    PREPROCESSOR_PATH,
    REPORTS_DIR,
    RF_BINARY_PATH,
    RF_MULTICLASS_PATH,
)
from src.data_loader import check_data_leakage_overlap, profile_dataset
from src.evaluation import (
    evaluate_binary_classifier,
    evaluate_isolation_forest,
    evaluate_multiclass_classifier,
)
from src.preprocessing import create_preprocessor, extract_targets


def _save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)


def train_all_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_paths: dict[str, Path | None] | None = None,
    random_state: int = 42,
    rf_estimators: int = 150,
    iso_estimators: int = 150,
    iso_contamination: str | float = "auto",
    max_categories: int = 30,
    models_dir: Path = MODELS_DIR,
    metrics_path: Path = METRICS_JSON_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Fit preprocessor and train supervised (binary + multiclass) & unsupervised models.

    Strictly fits preprocessing ONLY on `train_df` and evaluates on `test_df`.
    Isolation Forest is trained strictly WITHOUT labels.
    """
    train_profile = profile_dataset(train_df, name="training_set")
    test_profile = profile_dataset(test_df, name="testing_set")

    # 1. Extract targets first so they can never enter preprocessing
    y_train_bin, y_train_multi = extract_targets(train_df)
    y_test_bin, y_test_multi = extract_targets(test_df)

    # 2. Build & fit preprocessing ONLY on training data
    prep_start = time.perf_counter()
    preprocessor = create_preprocessor(train_df, max_categories=max_categories)
    preprocessor.version = PIPELINE_VERSION
    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)
    prep_time = time.perf_counter() - prep_start

    # Check exact row overlap leakage between official train and test splits
    leakage_check = check_data_leakage_overlap(train_df, test_df, preprocessor.required_features)

    # Determine whether multiclass attack categories are reliable/available
    has_multiclass = (
        y_train_multi is not None
        and y_test_multi is not None
        and y_train_multi.nunique() >= 2
    )

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "train_profile": train_profile,
            "test_profile": test_profile,
            "dataset_paths": {
                k: str(v) if v is not None else None for k, v in (dataset_paths or {}).items()
            },
            "leakage_check": leakage_check,
        },
        "preprocessing": {
            **preprocessor.to_metadata(),
            "fit_transform_time_sec": round(prep_time, 4),
        },
        "binary_models": {},
        "multiclass_models": {},
        "unsupervised_models": {},
    }

    trained_objects: dict[str, Any] = {"preprocessor": preprocessor}

    # 3. Random Forest Classifier (Binary)
    rf_bin = RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=None,
        min_samples_split=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    rf_bin.fit(X_train, y_train_bin)
    rf_bin_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    rf_bin_pred = rf_bin.predict(X_test)
    rf_bin_prob = rf_bin.predict_proba(X_test)[:, 1] if len(rf_bin.classes_) == 2 else None
    rf_bin_pred_time = time.perf_counter() - t0

    metrics["binary_models"]["random_forest"] = evaluate_binary_classifier(
        "Random Forest",
        y_test_bin,
        rf_bin_pred,
        y_prob=rf_bin_prob,
        train_time_sec=rf_bin_train_time,
        predict_time_sec=rf_bin_pred_time,
    )
    # Extract top feature importances from Random Forest
    if len(preprocessor.feature_names_out) == len(rf_bin.feature_importances_):
        fi_pairs = sorted(
            zip(preprocessor.feature_names_out, rf_bin.feature_importances_.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[:20]
        metrics["binary_models"]["random_forest"]["top_features"] = [
            {"feature": name, "importance": round(float(val), 6)} for name, val in fi_pairs
        ]
    trained_objects["random_forest_binary"] = rf_bin

    # 4. Decision Tree Classifier (Binary)
    dt_bin = DecisionTreeClassifier(
        max_depth=18,
        min_samples_split=5,
        class_weight="balanced",
        random_state=random_state,
    )
    t0 = time.perf_counter()
    dt_bin.fit(X_train, y_train_bin)
    dt_bin_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    dt_bin_pred = dt_bin.predict(X_test)
    dt_bin_prob = dt_bin.predict_proba(X_test)[:, 1] if len(dt_bin.classes_) == 2 else None
    dt_bin_pred_time = time.perf_counter() - t0

    metrics["binary_models"]["decision_tree"] = evaluate_binary_classifier(
        "Decision Tree",
        y_test_bin,
        dt_bin_pred,
        y_prob=dt_bin_prob,
        train_time_sec=dt_bin_train_time,
        predict_time_sec=dt_bin_pred_time,
    )
    trained_objects["decision_tree_binary"] = dt_bin

    # 5. Multiclass Attack Category Classifiers (if `attack_cat` is valid)
    multiclass_classes: list[str] = []
    if has_multiclass and y_train_multi is not None and y_test_multi is not None:
        y_tr_m = y_train_multi.to_numpy(dtype=str)
        y_te_m = y_test_multi.to_numpy(dtype=str)

        rf_multi = RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=None,
            min_samples_split=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
        t0 = time.perf_counter()
        rf_multi.fit(X_train, y_tr_m)
        rf_m_train_time = time.perf_counter() - t0
        multiclass_classes = [str(c) for c in rf_multi.classes_]

        t0 = time.perf_counter()
        rf_m_pred = rf_multi.predict(X_test)
        rf_m_prob = rf_multi.predict_proba(X_test)
        rf_m_pred_time = time.perf_counter() - t0

        metrics["multiclass_models"]["random_forest"] = evaluate_multiclass_classifier(
            "Random Forest (Multiclass)",
            y_te_m,
            rf_m_pred,
            classes=multiclass_classes,
            y_prob=rf_m_prob,
            train_time_sec=rf_m_train_time,
            predict_time_sec=rf_m_pred_time,
        )
        trained_objects["random_forest_multiclass"] = rf_multi

        dt_multi = DecisionTreeClassifier(
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=random_state,
        )
        t0 = time.perf_counter()
        dt_multi.fit(X_train, y_tr_m)
        dt_m_train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        dt_m_pred = dt_multi.predict(X_test)
        dt_m_prob = dt_multi.predict_proba(X_test)
        dt_m_pred_time = time.perf_counter() - t0

        metrics["multiclass_models"]["decision_tree"] = evaluate_multiclass_classifier(
            "Decision Tree (Multiclass)",
            y_te_m,
            dt_m_pred,
            classes=[str(c) for c in dt_multi.classes_],
            y_prob=dt_m_prob,
            train_time_sec=dt_m_train_time,
            predict_time_sec=dt_m_pred_time,
        )
        trained_objects["decision_tree_multiclass"] = dt_multi

    # 6. Isolation Forest (Strictly Unsupervised — NO labels passed to fit!)
    iso = IsolationForest(
        n_estimators=iso_estimators,
        contamination=iso_contamination,
        max_samples="auto",
        n_jobs=-1,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    iso.fit(X_train)
    iso_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    iso_raw_pred = iso.predict(X_test)
    # Negate decision_function so higher score == more anomalous
    iso_anomaly_score = -iso.decision_function(X_test)
    iso_pred_time = time.perf_counter() - t0

    metrics["unsupervised_models"]["isolation_forest"] = evaluate_isolation_forest(
        iso_raw_pred,
        iso_anomaly_score,
        y_true_binary=y_test_bin,
        train_time_sec=iso_train_time,
        predict_time_sec=iso_pred_time,
    )
    metrics["unsupervised_models"]["isolation_forest"]["contamination"] = str(iso_contamination)
    trained_objects["isolation_forest"] = iso

    # Save artifacts & metadata
    if save_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        _save_joblib(preprocessor, models_dir / PREPROCESSOR_PATH.name)
        _save_joblib(rf_bin, models_dir / RF_BINARY_PATH.name)
        _save_joblib(dt_bin, models_dir / DT_BINARY_PATH.name)
        _save_joblib(iso, models_dir / ISO_FOREST_PATH.name)

        saved_files = [
            PREPROCESSOR_PATH.name,
            RF_BINARY_PATH.name,
            DT_BINARY_PATH.name,
            ISO_FOREST_PATH.name,
        ]
        if "random_forest_multiclass" in trained_objects:
            _save_joblib(
                trained_objects["random_forest_multiclass"],
                models_dir / RF_MULTICLASS_PATH.name,
            )
            saved_files.append(RF_MULTICLASS_PATH.name)
        if "decision_tree_multiclass" in trained_objects:
            _save_joblib(
                trained_objects["decision_tree_multiclass"],
                models_dir / DT_MULTICLASS_PATH.name,
            )
            saved_files.append(DT_MULTICLASS_PATH.name)

        metadata = {
            "pipeline_version": PIPELINE_VERSION,
            "trained_at": metrics["generated_at"],
            "sklearn_version": sklearn.__version__,
            "random_state": random_state,
            "has_multiclass": has_multiclass,
            "multiclass_classes": multiclass_classes,
            "required_features": preprocessor.required_features,
            "numeric_features": preprocessor.numeric_cols,
            "categorical_features": preprocessor.categorical_cols,
            "excluded_columns": preprocessor.excluded_cols,
            "transformed_feature_count": len(preprocessor.feature_names_out),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "saved_artifacts": saved_files,
            "hyperparameters": {
                "rf_estimators": rf_estimators,
                "iso_estimators": iso_estimators,
                "iso_contamination": str(iso_contamination),
                "max_categories": max_categories,
            },
        }
        (models_dir / METADATA_PATH.name).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {"metrics": metrics, "objects": trained_objects}
