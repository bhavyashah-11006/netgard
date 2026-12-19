"""Unit tests for SQLite detection history persistence."""

from __future__ import annotations

from pathlib import Path

from src.database import DetectionHistoryDB


def test_database_crud_and_export(tmp_path: Path) -> None:
    db = DetectionHistoryDB(tmp_path / "test_history.db")
    assert db.fetch_history().empty

    row_id = db.log_analysis(
        filename=r"C:\secret\folder\traffic_sample.csv",
        total_records=100,
        normal_count=75,
        malicious_count=25,
        selected_model="Random Forest (Binary)",
        top_attack_category="DoS",
    )
    assert row_id > 0

    df = db.fetch_history()
    assert len(df) == 1
    # Verify directory path was stripped (no local path PII leakage)
    assert df.loc[0, "filename"] == "traffic_sample.csv"
    assert df.loc[0, "anomaly_percentage"] == 25.0

    stats = db.get_summary_stats()
    assert stats["total_runs"] == 1
    assert stats["total_records"] == 100
    assert stats["total_malicious"] == 25

    csv_bytes = db.export_csv_bytes()
    assert b"traffic_sample.csv" in csv_bytes

    assert db.delete_entry(row_id) is True
    assert db.fetch_history().empty

    db.log_analysis("a.csv", 10, 10, 0, "Decision Tree (Binary)")
    db.log_analysis("b.csv", 20, 15, 5, "Isolation Forest (Unsupervised)")
    deleted = db.clear_history()
    assert deleted == 2
    assert db.get_summary_stats()["total_runs"] == 0
