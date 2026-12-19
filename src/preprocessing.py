"""Reusable, leakage-free data preprocessing pipeline for NetGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_TARGET,
    EXCLUDED_FEATURE_COLUMNS,
    KNOWN_CATEGORICAL_COLUMNS,
    MULTICLASS_TARGET,
    TARGET_COLUMNS,
)
from src.data_loader import normalize_attack_category, normalize_column_names


def _replace_inf_with_nan(X: Any) -> Any:
    """Replace +inf / -inf with NaN inside numeric arrays or DataFrames."""
    if isinstance(X, pd.DataFrame):
        return X.replace([np.inf, -np.inf], np.nan)
    arr = np.asarray(X, dtype=np.float64)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def clean_categorical_series(series: pd.Series) -> pd.Series:
    """Normalize categorical strings cleanly while preserving missingness for imputation."""

    def _norm(val: Any) -> str:
        if pd.isna(val):
            return "unknown"
        text = str(val).strip().lower()
        if text in {"", "nan", "none", "null"}:
            return "unknown"
        if text == "-":
            return "none_dash"
        return text

    return series.map(_norm)


def select_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Determine numeric and categorical model input features while excluding targets/IDs.

    Returns:
        (numeric_cols, categorical_cols, excluded_cols_present)
    """
    excluded_present: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    excluded_lower = {c.lower() for c in EXCLUDED_FEATURE_COLUMNS} | {
        c.lower() for c in TARGET_COLUMNS
    }

    for col in df.columns:
        if col.lower() in excluded_lower:
            excluded_present.append(col)
            continue

        if col.lower() in KNOWN_CATEGORICAL_COLUMNS:
            categorical_cols.append(col)
            continue

        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            # Attempt numeric coercion for columns like ct_ftp_cmd stored as strings
            coerced = pd.to_numeric(df[col], errors="coerce")
            non_null_ratio = coerced.notna().mean() if len(df) else 0.0
            raw_non_null_ratio = df[col].notna().mean() if len(df) else 0.0
            if raw_non_null_ratio > 0 and non_null_ratio >= 0.85 * raw_non_null_ratio:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)

    # Assert no target leakage
    for col in numeric_cols + categorical_cols:
        if col.lower() in {c.lower() for c in TARGET_COLUMNS}:
            raise RuntimeError(f"Target leakage detected: '{col}' entered feature list.")

    return numeric_cols, categorical_cols, excluded_present


def sanitize_feature_frame(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Coerce and sanitize a DataFrame to exact numeric and categorical feature types.

    Handles missing columns? No — caller must validate schema first via validate_schema().
    """
    out = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)
        out[col] = numeric_series.astype(np.float64)

    for col in categorical_cols:
        out[col] = clean_categorical_series(df[col])

    return out


def validate_upload_schema(
    df: pd.DataFrame,
    required_features: list[str],
) -> dict[str, Any]:
    """Validate an uploaded CSV against the fitted preprocessor's required feature schema."""
    normalized_cols = list(normalize_column_names(df).columns)
    present_set = set(normalized_cols)
    missing = [col for col in required_features if col not in present_set]
    extra = [col for col in normalized_cols if col not in set(required_features)]
    return {
        "is_valid": len(missing) == 0,
        "missing_features": missing,
        "extra_columns": extra,
        "matched_count": len(required_features) - len(missing),
        "required_count": len(required_features),
        "total_rows": int(len(df)),
    }


def build_column_transformer(
    numeric_cols: list[str],
    categorical_cols: list[str],
    max_categories: int = 30,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with imputation, scaling, and safe OHE.

    Uses OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30) so:
      1. Unknown categories in uploaded CSVs never crash inference.
      2. High-cardinality fields like `proto` stay compact and fast on Windows.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=max_categories,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    if not transformers:
        raise ValueError("No valid numeric or categorical feature columns found.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


@dataclass
class NetGuardPreprocessor:
    """Serializable wrapper around the fitted ColumnTransformer + exact feature schema."""

    numeric_cols: list[str]
    categorical_cols: list[str]
    excluded_cols: list[str]
    transformer: ColumnTransformer
    feature_names_out: list[str]
    is_fitted: bool = False
    version: str = "1.0.0"

    @property
    def required_features(self) -> list[str]:
        return list(self.numeric_cols) + list(self.categorical_cols)

    def fit(self, train_df: pd.DataFrame) -> "NetGuardPreprocessor":
        """Fit strictly on the training DataFrame (no targets, no test data)."""
        normalized = normalize_column_names(train_df)
        X_clean = sanitize_feature_frame(normalized, self.numeric_cols, self.categorical_cols)
        self.transformer.fit(X_clean)
        self.feature_names_out = [str(n) for n in self.transformer.get_feature_names_out()]
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform test or uploaded traffic data using the exact fitted training pipeline."""
        if not self.is_fitted:
            raise RuntimeError("NetGuardPreprocessor must be fitted before calling transform().")

        normalized = normalize_column_names(df)
        validation = validate_upload_schema(normalized, self.required_features)
        if not validation["is_valid"]:
            missing_preview = ", ".join(validation["missing_features"][:10])
            suffix = (
                f" (+{len(validation['missing_features']) - 10} more)"
                if len(validation["missing_features"]) > 10
                else ""
            )
            raise ValueError(
                f"Input data is missing {len(validation['missing_features'])} required "
                f"feature column(s): {missing_preview}{suffix}"
            )

        X_clean = sanitize_feature_frame(normalized, self.numeric_cols, self.categorical_cols)
        transformed = self.transformer.transform(X_clean)
        return np.asarray(transformed, dtype=np.float32)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        self.fit(train_df)
        return self.transform(train_df)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "numeric_features": self.numeric_cols,
            "categorical_features": self.categorical_cols,
            "excluded_columns": self.excluded_cols,
            "required_feature_count": len(self.required_features),
            "transformed_feature_count": len(self.feature_names_out),
            "transformed_feature_names": self.feature_names_out,
        }


def create_preprocessor(
    train_df: pd.DataFrame,
    max_categories: int = 30,
) -> NetGuardPreprocessor:
    """Inspect a training DataFrame and build an unfitted NetGuardPreprocessor."""
    normalized = normalize_column_names(train_df)
    numeric_cols, categorical_cols, excluded_cols = select_feature_columns(normalized)
    transformer = build_column_transformer(numeric_cols, categorical_cols, max_categories=max_categories)
    return NetGuardPreprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        excluded_cols=excluded_cols,
        transformer=transformer,
        feature_names_out=[],
        is_fitted=False,
    )


def extract_targets(
    df: pd.DataFrame,
) -> tuple[np.ndarray, pd.Series | None]:
    """Extract validated binary (`label`) and optional multiclass (`attack_cat`) targets."""
    normalized = normalize_column_names(df)
    if BINARY_TARGET not in normalized.columns:
        raise ValueError(f"Target column '{BINARY_TARGET}' not found in dataset.")

    y_bin_raw = pd.to_numeric(normalized[BINARY_TARGET], errors="coerce")
    if y_bin_raw.isna().any():
        raise ValueError(
            f"Target column '{BINARY_TARGET}' contains {int(y_bin_raw.isna().sum())} "
            "missing or non-numeric value(s)."
        )
    y_binary = y_bin_raw.astype(int).to_numpy()
    unique_vals = set(np.unique(y_binary).tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Binary target '{BINARY_TARGET}' must contain only 0 and 1, found: {sorted(unique_vals)}"
        )

    y_multi: pd.Series | None = None
    if MULTICLASS_TARGET in normalized.columns:
        y_multi = normalize_attack_category(normalized[MULTICLASS_TARGET]).reset_index(drop=True)
        # Ensure label==0 aligns with Normal if attack_cat was Unknown
        y_multi.loc[(y_binary == 0) & (y_multi == "Unknown")] = "Normal"

    return y_binary, y_multi
