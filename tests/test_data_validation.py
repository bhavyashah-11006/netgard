"""Unit tests for dataset discovery, feature dictionary parsing, and CSV validation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.data_loader import (
    discover_dataset_files,
    load_feature_descriptions,
    load_traffic_csv,
    normalize_attack_category,
    normalize_column_names,
    profile_dataset,
)


def test_real_features_dictionary_loads_cleanly() -> None:
    """Verify the actual NUSW-NB15_features.csv present in workspace parses correctly."""
    features_path = discover_dataset_files()["features"]
    assert features_path is not None and features_path.is_file(), (
        "Expected NUSW-NB15_features.csv in dataset/ or project root."
    )
    df = load_feature_descriptions(features_path)
    assert len(df) == 49
    assert "name" in df.columns
    assert "description" in df.columns
    assert "canonical_name" in df.columns
    # Verify known raw typo alias (`ct_src_ ltm` -> `ct_src_ltm`)
    assert "ct_src_ltm" in set(df["canonical_name"].tolist())


def test_features_dictionary_rejected_as_traffic_data() -> None:
    """Ensure NUSW-NB15_features.csv can NEVER be loaded as a traffic dataset."""
    features_path = discover_dataset_files()["features"]
    assert features_path is not None and features_path.is_file()
    with pytest.raises(ValueError, match="feature description reference file"):
        load_traffic_csv(features_path)


def test_discover_dataset_files_reports_missing_honestly(tmp_path: Path) -> None:
    found = discover_dataset_files(search_dirs=[tmp_path])
    assert found["train"] is None
    assert found["test"] is None
    assert found["features"] is None


def test_normalize_column_names_and_attack_categories() -> None:
    df = pd.DataFrame(
        {
            "Smeansz": [100],
            "Res_bdy_len": [0],
            "ct_src_ ltm": [2],
            "Label": [1],
            "attack_cat": [" Backdoors "],
        }
    )
    norm = normalize_column_names(df)
    assert list(norm.columns) == ["smean", "response_body_len", "ct_src_ltm", "label", "attack_cat"]
    cleaned_cat = normalize_attack_category(norm["attack_cat"])
    assert cleaned_cat.iloc[0] == "Backdoor"


def test_empty_csv_raises_value_error(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("dur,proto,sbytes,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no rows"):
        load_traffic_csv(empty_csv)


def test_profile_dataset_counts_missing_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "dur": [0.5, 0.5, None],
            "sbytes": [100.0, 100.0, float("inf")],
            "proto": ["tcp", "tcp", "udp"],
            "label": [0, 0, 1],
            "attack_cat": ["Normal", "Normal", "DoS"],
        }
    )
    prof = profile_dataset(df, name="unit_test")
    assert prof["rows"] == 3
    assert prof["duplicate_rows"] == 1
    assert prof["total_missing_values"] == 1
    assert prof["infinite_values"] == 1
    assert prof["binary_distribution"]["0"] == 2
    assert prof["attack_category_distribution"]["DoS"] == 1


def test_load_traffic_csv_accepts_file_like_upload_object() -> None:
    """Verify Streamlit-style UploadedFile / BytesIO buffers load cleanly."""
    buf = BytesIO(b"dur,proto,sbytes,label\n0.25,tcp,512,0\n1.1,udp,4096,1\n")
    buf.name = "uploaded_sample.csv"
    df = load_traffic_csv(buf)
    assert len(df) == 2
    assert list(df.columns) == ["dur", "proto", "sbytes", "label"]
