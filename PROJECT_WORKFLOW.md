# NetGuard AI — Project Workflow

This document outlines the end-to-end engineering workflow for **NetGuard AI**, from raw dataset verification through model training, evaluation, testing, and interactive analysis.

## Phase 1: Dataset Verification & Schema Audit
1. Inspect workspace and `dataset/` directory using `src/data_loader.py`.
2. Load `NUSW-NB15_features.csv` **strictly as a feature dictionary** (never as training data).
3. Require the official pre-split traffic files:
   - `UNSW_NB15_training-set.csv`
   - `UNSW_NB15_testing-set.csv`
4. Guard against missing files without fabricating data or metrics.
5. Normalize column names, whitespace, and attack category labels (`Backdoor` / `Backdoors`, `Normal`).

## Phase 2: Data Quality & Leakage Audit
1. Profile row counts, column types, missing values, infinite values, and duplicate rows.
2. Check class balance for both binary (`label`) and multiclass (`attack_cat`) targets.
3. Exclude targets (`label`, `attack_cat`) and non-predictive identifiers (`id`, `srcip`, `dstip`, `sport`, `dsport`, `stime`, `ltime`) from input features.
4. Compute exact feature-row overlap between the official training and testing splits to monitor potential split leakage.

## Phase 3: Reusable Preprocessing Pipeline (`src/preprocessing.py`)
1. Separate numerical and categorical features programmatically.
2. Replace `+inf` / `-inf` with `NaN` prior to imputation.
3. Numerical branch: `SimpleImputer(strategy="median")` → `StandardScaler()`.
4. Categorical branch: missing-token normalization → `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30)`.
5. Fit the `ColumnTransformer` **strictly on the training split** and reuse the identical serialized pipeline for testing and CSV uploads.

## Phase 4: Model Training (`train_model.py` & `src/model_training.py`)
1. **Random Forest Classifier (Supervised)**: Binary (`label`) and Multiclass (`attack_cat`) with balanced subsample class weights.
2. **Decision Tree Classifier (Supervised)**: Binary and Multiclass baseline for side-by-side accuracy, speed, and interpretability comparison.
3. **Isolation Forest (Unsupervised)**: Trained **strictly without labels** on preprocessed traffic features; computes continuous anomaly scores (higher = more unusual).
4. Persist models, preprocessor, and compatibility metadata using Joblib and JSON.

## Phase 5: Evaluation (`src/evaluation.py`)
1. Evaluate all models strictly on the official UNSW-NB15 testing split.
2. Binary metrics: Accuracy, Precision, Recall, F1-score, False Positive Rate (FPR), False Negative Rate (FNR), ROC-AUC, confusion matrix, classification report, and timing.
3. Multiclass metrics: Accuracy, Macro & Weighted Precision/Recall/F1, Weighted OvR ROC-AUC, confusion matrix, and per-class report.
4. Unsupervised diagnostics: Flagged anomaly rate, score distribution statistics, and clearly labeled post-hoc comparison against ground-truth labels (for academic analysis only).

## Phase 6: Interactive Dashboard (`app.py`)
- **Dashboard**: KPIs, Normal vs. Malicious balance, Attack Categories, Protocols, Traffic Volume, Timestamps (when available), and Model Overview.
- **Traffic Analysis**: Upload CSV, validate schema, preview columns, run predictions with selected model, view confidence/anomaly scores, export CSV, and log summary to SQLite.
- **Threat Detection**: Inspect flagged malicious/anomalous traffic records with filtering and anomaly/confidence inspection.
- **Model Performance**: Side-by-side comparison table, ROC curves, confusion matrices, classification reports, feature importance, and Isolation Forest diagnostics.
- **Detection History**: SQLite-backed run log with CSV export and management controls.
- **About Project**: Problem statement, objectives, stack, dataset summary, supervised vs. unsupervised explanation, workflow, and honest limitations.

## Phase 7: Automated Testing & Reporting
1. Run `pytest` across data validation, preprocessing, prediction, and SQLite database test suites.
2. Generate `reports/project_report.pdf` using `python generate_report.py` with genuine evaluation metrics and screenshots (marking missing items clearly as `PENDING`).
