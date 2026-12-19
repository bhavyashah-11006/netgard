# NetGuard AI

**Machine Learning-Based Network Anomaly Detection and Classification System**

NetGuard AI is a modular, locally runnable Python and Streamlit application built to analyze recorded network traffic CSV files (specifically the **UNSW-NB15** benchmark dataset), classify connections as **Normal** or **Malicious / Attack**, identify multiclass attack categories, and detect statistically unusual traffic using unsupervised anomaly detection.

> **Scope Note:** NetGuard AI analyzes **recorded network traffic logs and uploaded CSV files**. It does **not** perform live packet sniffing, inline blocking, or future attack forecasting. Predictions and anomaly scores are probabilistic analytical outputs, not confirmed security incidents.

---

## Features

- **Leakage-Free Preprocessing Pipeline:** Reusable Scikit-learn `ColumnTransformer` fitted exclusively on the official training split, with infinite-value handling, median/mode imputation, feature scaling, and unknown-category-safe one-hot encoding.
- **Three Machine Learning Algorithms:**
  - **Random Forest Classifier** (supervised binary & multiclass classification)
  - **Decision Tree Classifier** (supervised binary & multiclass baseline comparison)
  - **Isolation Forest** (unsupervised anomaly detection trained strictly without labels)
- **Interactive 6-Page Streamlit Dashboard (Dark Cybersecurity Theme):**
  1. **Dashboard** — Traffic KPIs, class balance, attack categories, protocol mix, volume analysis, time trends (when timestamps exist), and model overview.
  2. **Traffic Analysis** — Upload CSV files, validate schemas, preview columns, run predictions, inspect confidence/anomaly scores, and export results as CSV.
  3. **Threat Detection** — Review flagged malicious/anomalous traffic records with interactive filters and category summaries.
  4. **Model Performance** — Compare Random Forest, Decision Tree, and Isolation Forest across Accuracy, Precision, Recall, F1-score, FPR, ROC-AUC, confusion matrices, and feature importances.
  5. **Detection History** — Persistent SQLite log of past analysis runs with CSV export and management tools.
  6. **About Project** — Architecture, supervised vs. unsupervised learning guide, dataset info, and limitations.
- **Standalone Training Script (`train_model.py`):** Decouples model training from the UI so Streamlit launches instantly without retraining.
- **Automated Test Suite (`pytest`):** Covers dataset validation, preprocessing, target-leakage checks, binary/multiclass/unsupervised inference, CSV export, and SQLite history.
- **Academic PDF Report Generator (`generate_report.py`):** Builds `reports/project_report.pdf` strictly from real workspace metrics and artifacts (explicitly marking missing items as `PENDING`).

---

## Evaluation Results (Official UNSW-NB15 Test Split — 82,332 Rows)

| Model | Accuracy | Precision | Recall | F1-Score | FPR | ROC-AUC | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Binary)** | 87.63% | 82.40% | 98.61% | 89.78% | 25.81% | 0.9820 | 26.14s |
| **Decision Tree (Binary)** | 89.38% | 86.82% | 95.16% | 90.80% | 17.70% | 0.9143 | 9.00s |

| Multiclass Model | Accuracy | Macro F1 | Weighted F1 | Train Time |
|---|---:|---:|---:|---:|
| **Random Forest (Multiclass)** | 73.98% | 51.41% | 77.81% | 28.07s |
| **Decision Tree (Multiclass)** | 67.44% | 47.85% | 72.83% | 10.41s |

- **Isolation Forest (Unsupervised, trained without labels):** Flagged **2,402 anomalies (2.92%)** in 1.31s. *(Post-hoc reference vs. test labels: Precision 40.13%, Recall 2.13%, F1 4.04%, FPR 3.89%, ROC-AUC 0.4310.)*
- **Leakage Audit:** **8,541 test rows (10.37%)** match exact feature vectors present in the official UNSW-NB15 training split.

## Screenshots

### Dashboard Overview
![NetGuard AI Dashboard](reports/screenshots/01_dashboard_overview.png)

### Model Performance Metrics
![Model Performance](reports/screenshots/02_model_performance_metrics.png)

### ROC Curves & Confusion Matrices
![Confusion Matrices](reports/screenshots/03_model_charts_confusion_matrices.png)

### Random Forest Feature Importances
![Feature Importances](reports/screenshots/04_feature_importances.png)

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Language & Data | Python 3, Pandas, NumPy |
| Machine Learning | Scikit-learn (`RandomForestClassifier`, `DecisionTreeClassifier`, `IsolationForest`) |
| Visualization | Plotly, Matplotlib, Seaborn |
| Frontend | Streamlit |
| Persistence | Joblib (models & pipeline), SQLite3 (detection history) |
| Testing & Reporting | Pytest, ReportLab |

No paid APIs, cloud services, or external AI endpoints are required. Runs fully locally on Windows.

---

## Dataset Setup (UNSW-NB15)

NetGuard AI uses the **official predefined UNSW-NB15 training and testing splits**:

- `UNSW_NB15_training-set.csv` (required)
- `UNSW_NB15_testing-set.csv` (required)
- `NUSW-NB15_features.csv` (feature dictionary reference — included at `dataset/NUSW-NB15_features.csv`; NOT training data)

### Obtaining the Dataset

Download the official CSV files from the [UNSW Research UNSW-NB15 Dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (under *Training and Testing Sets*) and place them inside:

```text
NetGuard/dataset/
├── UNSW_NB15_training-set.csv
└── UNSW_NB15_testing-set.csv
```

NetGuard AI automatically checks both `dataset/` and the project root. It **never** mixes or randomly re-splits the official train/test files, and **never** generates fake network traffic records if files are missing.

**Dataset Attribution:** Moustafa, N., & Slay, J. (2015). *UNSW-NB15: a comprehensive data set for network intrusion detection systems*. Military Communications and Information Systems Conference (MilCIS), IEEE.

---

## Project Architecture

```text
NetGuard/
├── app.py                        # 6-page Streamlit cybersecurity dashboard
├── train_model.py                # Standalone CLI model training & evaluation script
├── generate_report.py            # Generates reports/project_report.pdf from real results
├── dataset/
│   ├── README.md                 # Instructions & download links for UNSW-NB15 CSVs
│   └── NUSW-NB15_features.csv    # Original 49-entry feature description dictionary
├── src/
│   ├── __init__.py
│   ├── config.py                 # Central paths, schema rules, colors, model names
│   ├── data_loader.py            # Discovery, loading, feature-dict parser, quality profile
│   ├── preprocessing.py          # Leakage-free ColumnTransformer pipeline
│   ├── model_training.py         # Random Forest, Decision Tree, Isolation Forest training
│   ├── evaluation.py             # Binary, multiclass & anomaly diagnostics
│   ├── prediction.py             # Artifact loader, compatibility checks, CSV inference
│   ├── visualization.py          # Plotly & Matplotlib/Seaborn chart builders
│   └── database.py               # SQLite detection history store
├── models/
│   └── README.md                 # Model reproduction guide (large .pkl files gitignored)
├── reports/
│   ├── NetGuard_AI_Project_Report.pdf
│   ├── evaluation_metrics.json
│   └── screenshots/              # Verified Streamlit dashboard screenshots
├── tests/
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_database.py
├── requirements.txt
├── PROJECT_WORKFLOW.md
├── LICENSE
└── .gitignore
```

---

## Installation & Usage (Windows)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in dataset/

# 3. Train models and generate evaluation metrics (once)
python train_model.py

# 4. Launch the NetGuard AI web dashboard
streamlit run app.py
```

### Optional Commands

```powershell
# Run automated tests
pytest -v

# Generate / update the academic project report PDF
python generate_report.py
```

---

## Key Implementation Decisions

- **Feature Exclusion to Prevent Leakage:** `label`, `attack_cat`, `id`, `srcip`, `dstip`, `sport`, `dsport`, `stime`, and `ltime` are excluded from model input features (`stime`/`ltime` remain available for dashboard trend charts).
- **Unknown Categories:** `OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30)` prevents runtime crashes on unseen protocol/service/state tokens in uploaded CSVs and keeps feature dimensionality compact.
- **Unsupervised Integrity:** `IsolationForest` is fitted strictly on `X_train` without passing `label` or `attack_cat`. Post-hoc comparison with test labels is labeled explicitly as academic reference only.
- **Git Hygiene:** `.gitignore` excludes large dataset CSVs, trained `.pkl` binaries, and the local SQLite database so the repository stays clean for GitHub submission.

---

## Limitations

- Works on offline recorded CSV traffic logs only (no live packet capture).
- Does not predict future attacks; classifies and scores observed records.
- Rare attack classes (e.g., Worms, Shellcode, Analysis) have fewer training samples, which reduces macro-level recall.
- UNSW-NB15 reflects lab-generated traffic from 2015 and may not generalize unchanged to modern encrypted enterprise traffic.

---

## Future Improvements

- Offline PCAP-to-flow feature extraction integration.
- Cross-validated hyperparameter tuning inside the official training split.
- Per-record explainability (e.g., SHAP feature attributions).
- Gradient-boosted ensemble benchmarks and threshold calibration for SOC false-positive budgets.
