"""Central configuration, paths, and schema constants for NetGuard AI."""

from __future__ import annotations

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DB_PATH = PROJECT_ROOT / "netguard_history.db"

# Ensure expected runtime directories exist (non-destructive)
for _dir in (DATASET_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Expected dataset filenames (checked in dataset/ first, then project root)
TRAIN_FILE_CANDIDATES = [
    "UNSW_NB15_training-set.csv",
    "unsw_nb15_training-set.csv",
    "UNSW-NB15_training-set.csv",
]
TEST_FILE_CANDIDATES = [
    "UNSW_NB15_testing-set.csv",
    "unsw_nb15_testing-set.csv",
    "UNSW-NB15_testing-set.csv",
]
FEATURES_FILE_CANDIDATES = [
    "NUSW-NB15_features.csv",
    "UNSW-NB15_features.csv",
    "nusw-nb15_features.csv",
]

# Artifact paths
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"
RF_BINARY_PATH = MODELS_DIR / "random_forest.pkl"
DT_BINARY_PATH = MODELS_DIR / "decision_tree.pkl"
RF_MULTICLASS_PATH = MODELS_DIR / "random_forest_multiclass.pkl"
DT_MULTICLASS_PATH = MODELS_DIR / "decision_tree_multiclass.pkl"
ISO_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

METRICS_JSON_PATH = REPORTS_DIR / "evaluation_metrics.json"
REPORT_PDF_PATH = REPORTS_DIR / "project_report.pdf"

# Model compatibility version
PIPELINE_VERSION = "1.0.0"

# Target columns (never permitted as input features)
BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"
TARGET_COLUMNS = {BINARY_TARGET, MULTICLASS_TARGET}

# Identifier / non-predictive / leakage-prone columns excluded from model inputs.
# - `id`: sequential record index in UNSW-NB15 CSV splits.
# - `srcip`, `dstip`: specific lab IP addresses that cause overfitting to capture topology.
# - `sport`, `dsport`: ephemeral/source ports tied to capture session setup.
# - `stime`, `ltime`, `timestamp`: capture timestamps retained only for trend charts.
EXCLUDED_FEATURE_COLUMNS = {
    "id",
    "srcip",
    "dstip",
    "sport",
    "dsport",
    "stime",
    "ltime",
    "timestamp",
    "Unnamed: 0",
    "unnamed: 0",
}

# Known timestamp column candidates for trend analysis
TIMESTAMP_COLUMNS = ["stime", "ltime", "timestamp"]

# Canonical UNSW-NB15 column aliases (raw feature-file names -> official split names)
COLUMN_ALIASES = {
    "label": "label",
    "attack_cat": "attack_cat",
    "spkts": "spkts",
    "dpkts": "dpkts",
    "sload": "sload",
    "dload": "dload",
    "sinpkt": "sinpkt",
    "dinpkt": "dinpkt",
    "sjit": "sjit",
    "djit": "djit",
    "smeansz": "smean",
    "dmeansz": "dmean",
    "res_bdy_len": "response_body_len",
    "ct_src_ ltm": "ct_src_ltm",
    "ct_src_ltm": "ct_src_ltm",
}

# Preferred categorical columns in UNSW-NB15
KNOWN_CATEGORICAL_COLUMNS = ["proto", "service", "state"]

# Standard UNSW-NB15 attack category normalization map
ATTACK_CATEGORY_NORMALIZATION = {
    "normal": "Normal",
    "generic": "Generic",
    "exploits": "Exploits",
    "fuzzers": "Fuzzers",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "shellcode": "Shellcode",
    "worms": "Worms",
}

# Cybersecurity dark UI color palette
THEME = {
    "bg_primary": "#0A0F1C",
    "bg_secondary": "#111827",
    "bg_card": "#151E2E",
    "border": "#243247",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "accent_cyan": "#06B6D4",
    "accent_blue": "#3B82F6",
    "normal_green": "#10B981",
    "attack_red": "#EF4444",
    "warning_amber": "#F59E0B",
    "anomaly_purple": "#A855F7",
}

# Model registry keys and user-facing labels
MODEL_DISPLAY_NAMES = {
    "random_forest_binary": "Random Forest (Binary)",
    "decision_tree_binary": "Decision Tree (Binary)",
    "random_forest_multiclass": "Random Forest (Multiclass)",
    "decision_tree_multiclass": "Decision Tree (Multiclass)",
    "isolation_forest": "Isolation Forest (Unsupervised)",
}
