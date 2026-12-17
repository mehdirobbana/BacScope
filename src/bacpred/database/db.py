"""Thin SQLite repository. All SQL lives here so a PostgreSQL port touches one file."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from bacpred.config import TOOL_VERSION

log = logging.getLogger(__name__)
SCHEMA = Path(__file__).with_name("schema.sql")


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def exam_key(year: int, session: str, section: str, subject: str, regime: str = "standard") -> str:
    key = f"{year}_{session}_{section}_{subject}"
    return key if regime == "standard" else f"{key}_{regime}"


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        self._migrate()

    # Additive column migrations for databases created by an older schema.sql.
    _ADDED_COLUMNS = {
        "documents": {"content_url": "TEXT", "content_format": "TEXT"},
    }

    def _migrate(self) -> None:
        for table, cols in self._ADDED_COLUMNS.items():
            have = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col, decl in cols.items():
                if col not in have:
                    log.info("migrating: ALTER TABLE %s ADD COLUMN %s", table, col)
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---- runs -----------------------------------------------------------
    def start_run(self, source: str, params: dict[str, Any]) -> int:
        cur = self.conn.execute(
            "INSERT INTO crawl_runs (source, started_at, params_json, tool_version) VALUES (?,?,?,?)",
            (source, utcnow(), json.dumps(params, ensure_ascii=False), TOOL_VERSION),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, n_seen: int, n_errors: int, notes: str = "") -> None:
        self.conn.execute(
            "UPDATE crawl_runs SET finished_at=?, status=?, n_seen=?, n_errors=?, notes=? WHERE run_id=?",
            (utcnow(), status, n_seen, n_errors, notes, run_id),
        )
        self.conn.commit()

    # ---- provenance -----------------------------------------------------
    def add_source_record(self, run_id: int, source: str, key: str, page_url: str | None, raw: Any) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO source_records (run_id, source, source_key, page_url, raw_json, fetched_at)"
            " VALUES (?,?,?,?,?,?)",
            (run_id, source, key, page_url, json.dumps(raw, ensure_ascii=False, default=str), utcnow()),
        )

    # ---- vocab ----------------------------------------------------------
    def upsert_section(self, code: str, name_fr: str, legacy_prefix: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO sections (section_code, name_fr, legacy_prefix) VALUES (?,?,?)"
            " ON CONFLICT(section_code) DO UPDATE SET name_fr=excluded.name_fr,"
            " legacy_prefix=COALESCE(excluded.legacy_prefix, sections.legacy_prefix)",
            (code, name_fr, legacy_prefix),
        )

    def upsert_subject(self, code: str, name_fr: str) -> None:
        self.conn.execute(
            "INSERT INTO subjects (subject_code, name_fr) VALUES (?,?)"
            " ON CONFLICT(subject_code) DO UPDATE SET name_fr=excluded.name_fr",
            (code, name_fr),
        )

    def upsert_alias(self, alias: str, source: str, subject_code: str | None, verified: bool, note: str = "") -> None:
        self.conn.execute(
            "INSERT INTO subject_aliases (alias, source, subject_code, verified, note) VALUES (?,?,?,?,?)"
            " ON CONFLICT(alias, source) DO UPDATE SET subject_code=excluded.subject_code,"
            " verified=excluded.verified, note=excluded.note",
            (alias, source, subject_code, int(verified), note),
        )

    def known_sections(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT section_code FROM sections")}

    def known_subjects(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT subject_code FROM subjects")}

    # ---- exams & documents ---------------------------------------------
    def upsert_exam(self, run_id: int, year: int, session: str, section: str, subject: str,
                    regime: str = "standard") -> str:
        eid = exam_key(year, session, section, subject, regime)
        self.conn.execute(
            "INSERT INTO exams (exam_id, year, session, section_code, subject_code, regime,"
            " first_seen_run, last_seen_run) VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(exam_id) DO UPDATE SET last_seen_run=excluded.last_seen_run",
            (eid, year, session, section, subject, regime, run_id, run_id),
        )
        return eid

    def upsert_document(self, run_id: int, *, doc_id: str, kind: str, part_no: int, url: str,
                        url_raw: str, fmt: str, from_api: bool, from_legacy: bool,
                        repaired: bool = False) -> None:
        self.conn.execute(
            "INSERT INTO documents (document_id, kind, part_no, url, url_raw, url_repaired, format,"
            " found_in_api, found_in_legacy, first_seen_run, last_seen_run)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(document_id) DO UPDATE SET"
            "  found_in_api = MAX(documents.found_in_api, excluded.found_in_api),"
            "  found_in_legacy = MAX(documents.found_in_legacy, excluded.found_in_legacy),"
            "  last_seen_run = excluded.last_seen_run",
            (doc_id, kind, part_no, url, url_raw, int(repaired), fmt, int(from_api), int(from_legacy),
             run_id, run_id),
        )
        row = self.conn.execute("SELECT kind, part_no FROM documents WHERE document_id=?", (doc_id,)).fetchone()
        if (row["kind"], row["part_no"]) != (kind, part_no):
            self.add_issue(run_id, "conflicting_document_kind", "warning", document_id=doc_id, url=url,
                           detail=f"stored as {row['kind']}#{row['part_no']}, now seen as {kind}#{part_no}")

    def link(self, run_id: int, exam_id: str, doc_id: str, relation: str, via_api: bool, via_legacy: bool) -> None:
        self.conn.execute(
            "INSERT INTO exam_documents (exam_id, document_id, relation, via_api, via_legacy,"
            " first_seen_run, last_seen_run) VALUES (?,?,?,?,?,?,?)"
            " ON CONFLICT(exam_id, document_id) DO UPDATE SET"
            "  via_api = MAX(exam_documents.via_api, excluded.via_api),"
            "  via_legacy = MAX(exam_documents.via_legacy, excluded.via_legacy),"
            "  last_seen_run = excluded.last_seen_run",
            (exam_id, doc_id, relation, int(via_api), int(via_legacy), run_id, run_id),
        )

    def add_issue(self, run_id: int | None, issue_type: str, severity: str = "warning", *,
                  exam_id: str | None = None, document_id: str | None = None,
                  url: str | None = None, detail: str = "") -> None:
        self.conn.execute(
            "INSERT INTO data_quality_issues (run_id, exam_id, document_id, url, issue_type, severity,"
            " detail, detected_at) VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(issue_type, url, exam_id) DO UPDATE SET detail=excluded.detail, run_id=excluded.run_id",
            # '' instead of NULL so the UNIQUE constraint deduplicates repeated runs
            (run_id, exam_id or "", document_id, url or "", issue_type, severity, detail, utcnow()),
        )

    def update_document(self, doc_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE documents SET {cols} WHERE document_id=?", (*fields.values(), doc_id))
