# Dataset Directory — UNSW-NB15

Place the official **UNSW-NB15** pre-split CSV dataset files in this directory:

1. `UNSW_NB15_training-set.csv` (required)
2. `UNSW_NB15_testing-set.csv` (required)
3. `NUSW-NB15_features.csv` (feature description reference — included right here in `dataset/`)

> **Important:** `NUSW-NB15_features.csv` is **not** a traffic dataset. It describes the column names, data types, and meanings of UNSW-NB15 features. Do not rename it or feed it as training data.

## Where to Obtain UNSW-NB15

- Official source: [UNSW Research — UNSW-NB15 Dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- Download the CSV files from the official `Training and Testing Sets` folder:
  - `UNSW_NB15_training-set.csv` (~175,341 rows)
  - `UNSW_NB15_testing-set.csv` (~82,332 rows)

## After Placing the Files

Run from the project root:

```powershell
python train_model.py
```

This trains Random Forest, Decision Tree, and Isolation Forest strictly on the official training split, evaluates on the official testing split, saves models to `models/`, and writes real evaluation metrics to `reports/evaluation_metrics.json`.
