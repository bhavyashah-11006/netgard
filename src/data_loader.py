"""Dataset discovery, loading, feature dictionary parsing, and data quality profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, IO

import numpy as np
import pandas as pd

from src.config import (
    ATTACK_CATEGORY_NORMALIZATION,
    BINARY_TARGET,
    COLUMN_ALIASES,
    DATASET_DIR,
    FEATURES_FILE_CANDIDATES,
    MULTICLASS_TARGET,
    PROJECT_ROOT,
    TEST_FILE_CANDIDATES,
    TRAIN_FILE_CANDIDATES,
)


def _find_first_existing(candidates: list[str], search_dirs: list[Path] | None = None) -> Path | None:
    """Locate the first matching file across dataset/ and project root."""
    dirs = search_dirs or [DATASET_DIR, PROJECT_ROOT]
    for directory in dirs:
        if not directory.exists():
            continue
        # Exact match first
        for name in candidates:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        # Case-insensitive fallback
        lower_targets = {name.lower() for name in candidates}
        for entry in directory.iterdir():
            if entry.is_file() and entry.name.lower() in lower_targets:
                return entry
    return None


def discover_dataset_files(search_dirs: list[Path] | None = None) -> dict[str, Path | None]:
    """Return discovered paths for training CSV, testing CSV, and features dictionary CSV."""
    return {
        "train": _find_first_existing(TRAIN_FILE_CANDIDATES, search_dirs),
        "test": _find_first_existing(TEST_FILE_CANDIDATES, search_dirs),
        "features": _find_first_existing(FEATURES_FILE_CANDIDATES, search_dirs),
    }


def get_missing_dataset_files(search_dirs: list[Path] | None = None) -> list[str]:
    """Return human-readable list of required traffic dataset files that are missing."""
    found = discover_dataset_files(search_dirs)
    missing: list[str] = []
    if found["train"] is None:
        missing.append("UNSW_NB15_training-set.csv")
    if found["test"] is None:
        missing.append("UNSW_NB15_testing-set.csv")
    return missing


def load_feature_descriptions(path: Path | None = None) -> pd.DataFrame:
    """Load and clean the NUSW-NB15_features.csv reference file (NOT training data).

    Handles common Windows/latin-1 encoding quirks present in the official file
    (e.g. smart quotes and non-breaking characters).
    """
    target_path = path or discover_dataset_files()["features"]
    if target_path is None or not Path(target_path).is_file():
        return pd.DataFrame(columns=["no", "name", "type", "description"])

    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(target_path, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    else:
        raise ValueError(f"Could not decode feature description file {target_path}: {last_err}")

    df.columns = [str(c).strip().lower().rstrip(".") for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("str"):
            df[col] = df[col].astype(str).str.strip()

    # Standardize `name` for matching while preserving raw name display
    if "name" in df.columns:
        df["canonical_name"] = df["name"].str.strip().str.lower().map(
            lambda x: COLUMN_ALIASES.get(x, x)
        )
    return df


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase stripped canonical UNSW-NB15 names."""
    out = df.copy()
    new_cols: list[str] = []
    for col in out.columns:
        cleaned = str(col).strip().replace("\ufeff", "")
        lowered = cleaned.lower()
        new_cols.append(COLUMN_ALIASES.get(lowered, lowered))
    out.columns = new_cols
    return out


def normalize_attack_category(series: pd.Series) -> pd.Series:
    """Normalize attack_cat labels (trim whitespace, unify Backdoor/Backdoors casing)."""

    def _clean(val: Any) -> str:
        if pd.isna(val):
            return "Unknown"
        text = str(val).strip()
        if not text or text == "-":
            return "Unknown"
        return ATTACK_CATEGORY_NORMALIZATION.get(text.lower(), text)

    return series.map(_clean)


def load_traffic_csv(path: str | Path | IO[bytes], nrows: int | None = None) -> pd.DataFrame:
    """Load a UNSW-NB15 traffic CSV safely and normalize column names.

    Accepts either a filesystem path or a file-like object (such as Streamlit's
    ``UploadedFile`` / ``BytesIO``). Explicitly rejects the feature-description
    dictionary CSV so it can never be mistakenly treated as network traffic data.
    """
    is_file_like = hasattr(path, "read") and not isinstance(path, (str, Path))
    if is_file_like:
        source_name = str(getattr(path, "name", "uploaded.csv"))
        csv_source: str | Path | IO[bytes] = path
    else:
        csv_path = Path(path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {csv_path}")
        source_name = csv_path.name
        csv_source = csv_path

    df = None
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            if is_file_like and hasattr(csv_source, "seek"):
                csv_source.seek(0)
            df = pd.read_csv(csv_source, encoding=enc, low_memory=False, nrows=nrows)
            break
        except UnicodeDecodeError as exc:
            last_err = exc

    if df is None:
        raise ValueError(f"Unable to read CSV '{source_name}': {last_err}")

    if df.empty:
        raise ValueError(f"CSV file '{source_name}' contains no rows.")

    lower_cols = {str(c).strip().lower().rstrip(".") for c in df.columns}
    if {"no", "name", "type", "description"}.issubset(lower_cols) or (
        "description" in lower_cols and "name" in lower_cols and len(lower_cols) <= 5
    ):
        raise ValueError(
            f"'{source_name}' is the feature description reference file, "
            "NOT a network traffic dataset. Please provide UNSW_NB15_training-set.csv "
            "and UNSW_NB15_testing-set.csv."
        )

    df = normalize_column_names(df)

    # Normalize target columns if present
    if MULTICLASS_TARGET in df.columns:
        df[MULTICLASS_TARGET] = normalize_attack_category(df[MULTICLASS_TARGET])
        # If binary label is 0 and attack_cat was Unknown/blank, label it Normal
        if BINARY_TARGET in df.columns:
            lbl_num = pd.to_numeric(df[BINARY_TARGET], errors="coerce")
            mask_normal = (lbl_num == 0) & (df[MULTICLASS_TARGET] == "Unknown")
            df.loc[mask_normal, MULTICLASS_TARGET] = "Normal"

    if BINARY_TARGET in df.columns:
        df[BINARY_TARGET] = pd.to_numeric(df[BINARY_TARGET], errors="coerce")

    return df


def load_train_test_datasets(
    train_path: str | Path | None = None,
    test_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path | None]]:
    """Load the official predefined UNSW-NB15 training and testing splits.

    Never mixes or randomly re-splits the two official datasets.
    """
    discovered = discover_dataset_files()
    resolved_train = Path(train_path) if train_path else discovered["train"]
    resolved_test = Path(test_path) if test_path else discovered["test"]

    missing: list[str] = []
    if resolved_train is None or not resolved_train.is_file():
        missing.append("UNSW_NB15_training-set.csv")
    if resolved_test is None or not resolved_test.is_file():
        missing.append("UNSW_NB15_testing-set.csv")

    if missing:
        raise FileNotFoundError(
            "Missing required UNSW-NB15 traffic dataset file(s): "
            + ", ".join(missing)
            + f". Place them in '{DATASET_DIR}' (or the project root)."
        )

    train_df = load_traffic_csv(resolved_train)
    test_df = load_traffic_csv(resolved_test)

    if BINARY_TARGET not in train_df.columns or BINARY_TARGET not in test_df.columns:
        raise ValueError(
            f"Both training and testing datasets must contain the '{BINARY_TARGET}' target column."
        )

    return train_df, test_df, {
        "train": resolved_train,
        "test": resolved_test,
        "features": discovered["features"],
    }


def profile_dataset(df: pd.DataFrame, name: str = "dataset") -> dict[str, Any]:
    """Generate a factual quality and distribution profile for a traffic DataFrame."""
    numeric_df = df.select_dtypes(include=[np.number])
    inf_count = 0
    if not numeric_df.empty:
        inf_count = int(np.isinf(numeric_df.to_numpy(dtype=np.float64, na_value=np.nan)).sum())

    missing_per_col = df.isna().sum()
    missing_cols = {
        str(col): int(count) for col, count in missing_per_col.items() if count > 0
    }

    dtype_summary: dict[str, int] = {}
    for dt in df.dtypes.astype(str):
        dtype_summary[dt] = dtype_summary.get(dt, 0) + 1

    profile: dict[str, Any] = {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isna().sum().sum()),
        "columns_with_missing": missing_cols,
        "infinite_values": inf_count,
        "numeric_columns": int(numeric_df.shape[1]),
        "categorical_columns": int(df.shape[1] - numeric_df.shape[1]),
        "dtype_summary": dtype_summary,
        "column_names": [str(c) for c in df.columns],
    }

    if BINARY_TARGET in df.columns:
        vc = df[BINARY_TARGET].value_counts(dropna=False)
        profile["binary_distribution"] = {str(k): int(v) for k, v in vc.items()}

    if MULTICLASS_TARGET in df.columns:
        vc_multi = df[MULTICLASS_TARGET].value_counts(dropna=False)
        profile["attack_category_distribution"] = {str(k): int(v) for k, v in vc_multi.items()}

    return profile


def check_data_leakage_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Check exact duplicate feature rows appearing in both train and test splits."""
    common_cols = [c for c in feature_cols if c in train_df.columns and c in test_df.columns]
    if not common_cols:
        return {"checked_columns": 0, "overlapping_unique_rows": 0, "overlap_warning": False}

    # Hash rows for memory efficiency on large UNSW-NB15 splits
    train_hashes = pd.util.hash_pandas_object(train_df[common_cols].fillna("__NA__"), index=False)
    test_hashes = pd.util.hash_pandas_object(test_df[common_cols].fillna("__NA__"), index=False)
    train_set = set(train_hashes.unique())
    overlap_count = int(test_hashes.isin(train_set).sum())
    overlap_pct = float(overlap_count / len(test_df) * 100.0) if len(test_df) else 0.0

    return {
        "checked_columns": len(common_cols),
        "test_rows_matching_train": overlap_count,
        "overlap_percentage": round(overlap_pct, 3),
        "overlap_warning": overlap_pct > 5.0,
    }
