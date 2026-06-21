from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from models.ade import ADERecord, RunSummary

DB_PATH = Path("ade.db")


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


class Database:
    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = path
        self._init()

    def _init(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id          TEXT PRIMARY KEY,
                    drug        TEXT NOT NULL,
                    reaction    TEXT,
                    started_at  TEXT NOT NULL,
                    finished_at TEXT,
                    total_scraped INTEGER DEFAULT 0,
                    total_ade     INTEGER DEFAULT 0,
                    by_source   TEXT DEFAULT '{}',
                    by_severity TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS ade_records (
                    id               TEXT PRIMARY KEY,
                    run_id           TEXT NOT NULL,
                    source           TEXT NOT NULL,
                    url              TEXT NOT NULL,
                    is_ade           INTEGER NOT NULL,
                    confidence       REAL NOT NULL,
                    drug_name        TEXT NOT NULL,
                    adverse_event    TEXT NOT NULL,
                    severity         TEXT NOT NULL,
                    patient_age      TEXT,
                    patient_sex      TEXT,
                    outcome          TEXT,
                    verbatim_excerpt TEXT NOT NULL,
                    posted_at        TEXT,
                    scraped_at       TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_ade_url ON ade_records(url);
            """)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def start_run(self, run: RunSummary) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO runs (id, drug, reaction, started_at) VALUES (?, ?, ?, ?)",
                (run.run_id, run.drug, run.reaction, _iso(run.started_at)),
            )

    def finish_run(self, run: RunSummary) -> None:
        with self._conn() as conn:
            conn.execute(
                """UPDATE runs SET finished_at=?, total_scraped=?, total_ade=?,
                   by_source=?, by_severity=? WHERE id=?""",
                (
                    _iso(run.finished_at),
                    run.total_scraped,
                    run.total_ade,
                    json.dumps(run.by_source),
                    json.dumps(run.by_severity),
                    run.run_id,
                ),
            )

    def insert_record(self, record: ADERecord, run_id: str) -> bool:
        """Insert a record; returns True if inserted, False if duplicate URL."""
        with self._conn() as conn:
            try:
                conn.execute(
                    """INSERT INTO ade_records
                       (id, run_id, source, url, is_ade, confidence, drug_name,
                        adverse_event, severity, patient_age, patient_sex, outcome,
                        verbatim_excerpt, posted_at, scraped_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        record.id,
                        run_id,
                        record.source,
                        record.url,
                        int(record.is_ade),
                        record.confidence,
                        record.drug_name,
                        record.adverse_event,
                        record.severity,
                        record.patient_age,
                        record.patient_sex,
                        record.outcome,
                        record.verbatim_excerpt,
                        _iso(record.posted_at),
                        _iso(record.scraped_at),
                    ),
                )
                return True
            except sqlite3.IntegrityError:
                return False

    def get_ade_records(self, run_id: str) -> list[ADERecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM ade_records WHERE run_id=? AND is_ade=1 ORDER BY confidence DESC",
                (run_id,),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def url_exists(self, url: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM ade_records WHERE url=? LIMIT 1", (url,)
            ).fetchone()
        return row is not None


def _row_to_record(row: sqlite3.Row) -> ADERecord:
    d = dict(row)
    return ADERecord(
        id=d["id"],
        source=d["source"],
        url=d["url"],
        is_ade=bool(d["is_ade"]),
        confidence=d["confidence"],
        drug_name=d["drug_name"],
        adverse_event=d["adverse_event"],
        severity=d["severity"],
        patient_age=d["patient_age"],
        patient_sex=d["patient_sex"],
        outcome=d["outcome"],
        verbatim_excerpt=d["verbatim_excerpt"],
        posted_at=datetime.fromisoformat(d["posted_at"]) if d["posted_at"] else None,
        scraped_at=datetime.fromisoformat(d["scraped_at"]),
    )
