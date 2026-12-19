"""Unit tests for leakage-free preprocessing, imputation, scaling, and unknown categories."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    create_preprocessor,
    extract_targets,
    select_feature_columns,
    validate_upload_schema,
)


def _sample_unit_fixture() -> pd.DataFrame:
    """Minimal synthetic unit-test fixture (NOT used as real project dataset or metrics)."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "srcip": ["10.0.0.1"] * 6,
            "dstip": ["10.0.0.2"] * 6,
            "stime": [1421927414, 1421927415, 1421927416, 1421927417, 1421927418, 1421927419],
            "dur": [0.1, 0.2, np.nan, np.inf, 1.5, 0.8],
            "proto": ["tcp", "udp", "tcp", None, "icmp", "tcp"],
            "service": ["http", "-", "dns", "http", "-", "ftp"],
            "state": ["FIN", "INT", "FIN", "CON", "INT", "FIN"],
            "sbytes": [200, 120, 400, 5000, 60, 800],
            "dbytes": [300, 0, 500, 200, 0, 900],
            "attack_cat": ["Normal", "Generic", "Normal", "DoS", "Fuzzers", "Normal"],
            "label": [0, 1, 0, 1, 1, 0],
        }
    )


def test_select_feature_columns_excludes_targets_and_identifiers() -> None:
    df = _sample_unit_fixture()
    num_cols, cat_cols, excluded = select_feature_columns(df)
    features = set(num_cols + cat_cols)
    assert "label" not in features
    assert "attack_cat" not in features
    assert "id" not in features
    assert "srcip" not in features
    assert "dstip" not in features
    assert "stime" not in features
    assert {"dur", "sbytes", "dbytes"}.issubset(set(num_cols))
    assert {"proto", "service", "state"}.issubset(set(cat_cols))
    assert "label" in excluded and "attack_cat" in excluded


def test_preprocessor_handles_nan_inf_and_unknown_categories() -> None:
    train_df = _sample_unit_fixture()
    prep = create_preprocessor(train_df, max_categories=10)
    X_train = prep.fit_transform(train_df)
    assert np.isfinite(X_train).all()
    assert X_train.shape[0] == len(train_df)

    # New upload with unseen proto/service/state + missing + -inf + extra column
    unseen_df = pd.DataFrame(
        {
            "dur": [-np.inf, np.nan],
            "proto": ["sctp_unknown_proto", "tcp"],
            "service": ["custom_svc", "http"],
            "state": ["NEW_STATE", "FIN"],
            "sbytes": [150, 900],
            "dbytes": [250, 100],
            "extra_unused_col": ["foo", "bar"],
        }
    )
    X_new = prep.transform(unseen_df)
    assert X_new.shape == (2, X_train.shape[1])
    assert np.isfinite(X_new).all()


def test_validate_upload_schema_catches_missing_columns() -> None:
    train_df = _sample_unit_fixture()
    prep = create_preprocessor(train_df)
    prep.fit(train_df)

    bad_df = pd.DataFrame({"dur": [0.1], "proto": ["tcp"]})
    val = validate_upload_schema(bad_df, prep.required_features)
    assert val["is_valid"] is False
    assert "sbytes" in val["missing_features"]
    with pytest.raises(ValueError, match="missing"):
        prep.transform(bad_df)


def test_extract_targets_validates_binary_values() -> None:
    bad_df = _sample_unit_fixture().copy()
    bad_df.loc[0, "label"] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        extract_targets(bad_df)
