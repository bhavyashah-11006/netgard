"""Integration tests for model training, persistence, loading, inference, and CSV export.

Uses tiny in-memory synthetic unit-test fixtures strictly to verify software logic
in isolation (saved only to pytest's tmp_path, NEVER into models/ or reports/).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.model_training import train_all_models
from src.prediction import (
    check_artifacts_exist,
    load_model_bundle,
    predict_traffic,
    predictions_to_csv_bytes,
)


def _make_unit_test_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(90):
        cls_idx = i % 3
        if cls_idx == 0:
            rows.append(
                {
                    "id": i + 1,
                    "dur": float(rng.uniform(0.05, 0.4)),
                    "proto": "tcp",
                    "service": "http",
                    "state": "FIN",
                    "sbytes": int(rng.integers(200, 600)),
                    "dbytes": int(rng.integers(300, 900)),
                    "spkts": int(rng.integers(4, 12)),
                    "dpkts": int(rng.integers(4, 12)),
                    "rate": float(rng.uniform(10, 50)),
                    "attack_cat": "Normal",
                    "label": 0,
                }
            )
        elif cls_idx == 1:
            rows.append(
                {
                    "id": i + 1,
                    "dur": float(rng.uniform(1.0, 4.0)),
                    "proto": "udp",
                    "service": "dns",
                    "state": "INT",
                    "sbytes": int(rng.integers(5000, 12000)),
                    "dbytes": int(rng.integers(0, 50)),
                    "spkts": int(rng.integers(40, 100)),
                    "dpkts": int(rng.integers(0, 2)),
                    "rate": float(rng.uniform(400, 900)),
                    "attack_cat": "DoS",
                    "label": 1,
                }
            )
        else:
            rows.append(
                {
                    "id": i + 1,
                    "dur": float(rng.uniform(0.5, 1.2)),
                    "proto": "tcp",
                    "service": "ftp",
                    "state": "CON",
                    "sbytes": int(rng.integers(1500, 3000)),
                    "dbytes": int(rng.integers(100, 300)),
                    "spkts": int(rng.integers(15, 30)),
                    "dpkts": int(rng.integers(2, 6)),
                    "rate": float(rng.uniform(100, 250)),
                    "attack_cat": "Exploits",
                    "label": 1,
                }
            )
    full = pd.DataFrame(rows)
    return full.iloc[:60].reset_index(drop=True), full.iloc[60:].reset_index(drop=True)


def test_end_to_end_train_save_load_predict_and_export(tmp_path: Path) -> None:
    train_df, test_df = _make_unit_test_split()
    models_dir = tmp_path / "models"
    metrics_path = tmp_path / "reports" / "evaluation_metrics.json"

    result = train_all_models(
        train_df=train_df,
        test_df=test_df,
        rf_estimators=15,
        iso_estimators=15,
        models_dir=models_dir,
        metrics_path=metrics_path,
        save_artifacts=True,
    )

    assert metrics_path.is_file()
    status = check_artifacts_exist(models_dir)
    assert all(status.values())

    bundle = load_model_bundle(models_dir=models_dir, metrics_path=metrics_path)
    assert bundle.is_ready
    assert set(bundle.available_model_keys) == {
        "random_forest_binary",
        "decision_tree_binary",
        "random_forest_multiclass",
        "decision_tree_multiclass",
        "isolation_forest",
    }

    # Test upload without target columns and with an unknown category
    upload_df = test_df.drop(columns=["label", "attack_cat"]).copy()
    upload_df.loc[0, "proto"] = "unseen_proto"

    for key in bundle.available_model_keys:
        res_df, summary = predict_traffic(upload_df, bundle, key)
        assert len(res_df) == len(upload_df)
        assert summary["total_records"] == len(upload_df)
        assert "predicted_class" in res_df.columns
        assert "anomaly_score" in res_df.columns
        assert "prediction_status" in res_df.columns
        csv_bytes = predictions_to_csv_bytes(res_df)
        assert b"record_id" in csv_bytes

    # Verify multiclass metrics contain macro and weighted averages
    mc = result["metrics"]["multiclass_models"]["random_forest"]
    assert "f1_macro" in mc and "f1_weighted" in mc
    # Verify unsupervised model notes that labels were not used
    iso = result["metrics"]["unsupervised_models"]["isolation_forest"]
    assert "WITHOUT attack labels" in iso["note"]
