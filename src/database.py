"""SQLite persistence layer for NetGuard AI detection history."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH


class DetectionHistoryDB:
    """Lightweight SQLite store for analysis run summaries (no sensitive PII stored)."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    total_records INTEGER NOT NULL,
                    normal_count INTEGER NOT NULL,
                    malicious_count INTEGER NOT NULL,
                    anomaly_percentage REAL NOT NULL,
                    selected_model TEXT NOT NULL,
                    top_attack_category TEXT,
                    notes TEXT
                )
                """
            )
            conn.commit()

    def log_analysis(
        self,
        filename: str,
        total_records: int,
        normal_count: int,
        malicious_count: int,
        selected_model: str,
        top_attack_category: str | None = None,
        notes: str | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Insert a detection run summary and return its row ID."""
        if total_records < 0 or normal_count < 0 or malicious_count < 0:
            raise ValueError("Record counts must be non-negative.")

        ts = timestamp or datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        anomaly_pct = (malicious_count / total_records * 100.0) if total_records > 0 else 0.0

        safe_filename = Path(filename).name[:255]  # strip directory path to avoid leaking local paths

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_history (
                    timestamp, filename, total_records, normal_count,
                    malicious_count, anomaly_percentage, selected_model,
                    top_attack_category, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    safe_filename,
                    int(total_records),
                    int(normal_count),
                    int(malicious_count),
                    round(float(anomaly_pct), 2),
                    str(selected_model),
                    str(top_attack_category) if top_attack_category else "N/A",
                    str(notes) if notes else "",
                ),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def fetch_history(self, limit: int = 500) -> pd.DataFrame:
        """Fetch detection history ordered from most recent to oldest."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT id, timestamp, filename, total_records, normal_count,
                       malicious_count, anomaly_percentage, selected_model,
                       top_attack_category, notes
                FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )
        return df

    def get_summary_stats(self) -> dict[str, Any]:
        """Return aggregate statistics across all saved analysis runs."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(total_records), 0) AS total_records,
                    COALESCE(SUM(normal_count), 0) AS total_normal,
                    COALESCE(SUM(malicious_count), 0) AS total_malicious
                FROM detection_history
                """
            ).fetchone()

        return {
            "total_runs": int(row["total_runs"]),
            "total_records": int(row["total_records"]),
            "total_normal": int(row["total_normal"]),
            "total_malicious": int(row["total_malicious"]),
        }

    def delete_entry(self, entry_id: int) -> bool:
        """Delete a single history entry by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM detection_history WHERE id = ?", (int(entry_id),))
            conn.commit()
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        """Remove all records from detection_history and return count deleted."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM detection_history")
            conn.commit()
            return int(cursor.rowcount)

    def export_csv_bytes(self, limit: int = 10000) -> bytes:
        """Export history table to UTF-8 CSV bytes for download."""
        return self.fetch_history(limit=limit).to_csv(index=False).encode("utf-8")
