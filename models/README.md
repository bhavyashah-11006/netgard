# Models Directory

This directory stores trained Machine Learning model binaries and preprocessing artifacts generated locally by running:

```powershell
python train_model.py
```

## Generated Artifacts (Gitignored)

Large serialized `.pkl` binaries are **not committed** to GitHub (for example, `random_forest_multiclass.pkl` exceeds GitHub's 100 MB single-file limit):

| File | Description |
|---|---|
| `preprocessing_pipeline.pkl` | Fitted Scikit-learn `ColumnTransformer` (imputation, scaling, one-hot encoding) |
| `random_forest.pkl` | Trained Random Forest binary classifier (`label`) |
| `decision_tree.pkl` | Trained Decision Tree binary classifier (`label`) |
| `random_forest_multiclass.pkl` | Trained Random Forest multiclass classifier (`attack_cat`) |
| `decision_tree_multiclass.pkl` | Trained Decision Tree multiclass classifier (`attack_cat`) |
| `isolation_forest.pkl` | Unsupervised Isolation Forest anomaly detector (trained without labels) |
| `model_metadata.json` | Training timestamp, feature schema, hyperparameters, and compatibility version |

## Reproducing the Models

1. Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` in `../dataset/` (see `../dataset/README.md`).
2. Run `python train_model.py` from the project root.
3. All artifacts above will be recreated deterministically (`random_state=42`).
