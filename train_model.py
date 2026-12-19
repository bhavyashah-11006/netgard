"""Standalone model training script for NetGuard AI.

Usage:
    python train_model.py
    python train_model.py --train dataset/UNSW_NB15_training-set.csv --test dataset/UNSW_NB15_testing-set.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import DATASET_DIR, METRICS_JSON_PATH, MODELS_DIR, REPORTS_DIR
from src.data_loader import (
    discover_dataset_files,
    get_missing_dataset_files,
    load_feature_descriptions,
    load_train_test_datasets,
)
from src.model_training import train_all_models
from src.visualization import save_confusion_matrix_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NetGuard AI models on the official UNSW-NB15 dataset splits."
    )
    parser.add_argument("--train", type=str, default=None, help="Path to UNSW_NB15_training-set.csv")
    parser.add_argument("--test", type=str, default=None, help="Path to UNSW_NB15_testing-set.csv")
    parser.add_argument("--rf-estimators", type=int, default=150, help="Number of Random Forest trees")
    parser.add_argument("--iso-estimators", type=int, default=150, help="Number of Isolation Forest trees")
    parser.add_argument(
        "--contamination",
        type=str,
        default="auto",
        help="Isolation Forest contamination ('auto' or float in (0, 0.5]).",
    )
    parser.add_argument("--max-categories", type=int, default=30, help="Max one-hot categories per feature")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def _parse_contamination(raw: str) -> str | float:
    if raw.strip().lower() == "auto":
        return "auto"
    val = float(raw)
    if not (0.0 < val <= 0.5):
        raise ValueError("--contamination must be 'auto' or a float in (0, 0.5].")
    return val


def main() -> int:
    args = parse_args()

    print("=" * 68)
    print("  NETGUARD AI — Machine Learning Training Pipeline")
    print("=" * 68)

    discovered = discover_dataset_files()
    if discovered["features"]:
        feat_df = load_feature_descriptions(discovered["features"])
        print(f"[INFO] Feature reference file detected: {discovered['features'].name} ({len(feat_df)} entries)")
    else:
        print("[WARN] NUSW-NB15_features.csv not found (optional reference metadata).")

    if args.train is None or args.test is None:
        missing = get_missing_dataset_files()
        if missing:
            print("\n[ERROR] Cannot start training — required traffic dataset file(s) are missing:")
            for name in missing:
                print(f"   - {name}")
            print(f"\nPlace the official UNSW-NB15 CSV files inside:\n   {DATASET_DIR}")
            print("\nNetGuard AI will NOT generate synthetic traffic data or invent metrics.")
            return 1

    try:
        contamination = _parse_contamination(args.contamination)
        print("\n[1/4] Loading official UNSW-NB15 training and testing splits...")
        train_df, test_df, paths = load_train_test_datasets(args.train, args.test)
        print(f"      Training set : {paths['train']} ({len(train_df):,} rows, {train_df.shape[1]} cols)")
        print(f"      Testing set  : {paths['test']} ({len(test_df):,} rows, {test_df.shape[1]} cols)")

        print("\n[2/4] Preprocessing & training Random Forest, Decision Tree, and Isolation Forest...")
        result = train_all_models(
            train_df=train_df,
            test_df=test_df,
            dataset_paths=paths,
            random_state=args.random_state,
            rf_estimators=args.rf_estimators,
            iso_estimators=args.iso_estimators,
            iso_contamination=contamination,
            max_categories=args.max_categories,
            models_dir=MODELS_DIR,
            metrics_path=METRICS_JSON_PATH,
            save_artifacts=True,
        )
        metrics = result["metrics"]

        print("\n[3/4] Generating confusion matrix plots for report...")
        for key, m in metrics.get("binary_models", {}).items():
            save_confusion_matrix_png(
                m["confusion_matrix"],
                m["labels"],
                f"{m['model_name']} — Binary Confusion Matrix",
                REPORTS_DIR / f"cm_{key}_binary.png",
            )
        for key, m in metrics.get("multiclass_models", {}).items():
            save_confusion_matrix_png(
                m["confusion_matrix"],
                m["labels"],
                f"{m['model_name']} — Multiclass Confusion Matrix",
                REPORTS_DIR / f"cm_{key}_multiclass.png",
            )

        print("\n[4/4] Training complete! Evaluation summary (official test split):")
        print("-" * 68)
        for m in metrics.get("binary_models", {}).values():
            print(
                f"  {m['model_name']:<26} | Acc: {m['accuracy']:.4f} | "
                f"Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | "
                f"F1: {m['f1_score']:.4f} | FPR: {m['false_positive_rate']:.4f}"
            )
        for m in metrics.get("multiclass_models", {}).values():
            print(
                f"  {m['model_name']:<26} | Acc: {m['accuracy']:.4f} | "
                f"Macro-F1: {m['f1_macro']:.4f} | W-F1: {m['f1_weighted']:.4f}"
            )
        iso_m = metrics.get("unsupervised_models", {}).get("isolation_forest")
        if iso_m:
            print(
                f"  {'Isolation Forest':<26} | Flagged Anomalies: "
                f"{iso_m['flagged_anomalies']:,} ({iso_m['anomaly_rate_pct']:.2f}%) [unsupervised]"
            )
        print("-" * 68)
        print(f"Saved models   -> {MODELS_DIR}")
        print(f"Saved metrics  -> {METRICS_JSON_PATH}")
        return 0

    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
