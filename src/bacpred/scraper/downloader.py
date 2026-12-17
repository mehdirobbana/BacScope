"""Download selected documents, verify them and record light PDF properties.

Downloading is opt-in and filtered (year / section / subject / kind) — the
catalog is collected first and files are fetched only for what is studied.
Files are content-addressed in the DB by SHA-256; identical bytes reached
through different URLs are reported as duplicates.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from bacpred.config import SETTINGS
from bacpred.database.db import Database, utcnow
from bacpred.scraper.http import FetchError, PoliteSession
from bacpred.scraper.urls import normalize_url

log = logging.getLogger(__name__)

# Below this many text-layer characters per page a PDF page is treated as
# scanned / image-only (the 2025 math paper has 0 on every page).
OCR_CHARS_PER_PAGE = 50


@dataclass
class Selection:
    years: list[int] | None = None
    sections: list[str] | None = None
    subjects: list[str] | None = None
    kinds: list[str] | None = None
    sessions: list[str] | None = None
    limit: int | None = None
    redownload: bool = False

    def sql(self) -> tuple[str, list]:
        """Select documents linked to any exam matching the filters (so a shared
        paper is fetched for every section that uses it), stored once under its
        owning exam's path."""
        where, args = ["1=1"], []
        for col, vals in (("e.year", self.years), ("e.section_code", self.sections),
                          ("e.subject_code", self.subjects), ("d.kind", self.kinds),
                          ("e.session", self.sessions)):
            if vals:
                where.append(f"{col} IN ({','.join('?' * len(vals))})")
                args.extend(vals)
        if not self.redownload:
            where.append("d.sha256 IS NULL")
        q = f"""
            WITH sel AS (
                SELECT DISTINCT d.document_id FROM documents d
                JOIN exam_documents ed ON ed.document_id = d.document_id
                JOIN exams e ON e.exam_id = ed.exam_id
                WHERE {' AND '.join(where)}),
            owner AS (
                SELECT ed.document_id, e.*, ROW_NUMBER() OVER (
                    PARTITION BY ed.document_id ORDER BY ed.relation = 'shared', e.exam_id) AS rn
                FROM exam_documents ed JOIN exams e ON e.exam_id = ed.exam_id)
            SELECT d.document_id, d.url, d.kind, d.part_no, d.format, o.exam_id, o.year, o.session,
                   o.section_code, o.subject_code, o.regime
            FROM documents d JOIN sel USING (document_id)
            JOIN owner o ON o.document_id = d.document_id AND o.rn = 1
            ORDER BY o.year DESC, o.exam_id, d.kind, d.part_no"""
        if self.limit:
            q += f" LIMIT {int(self.limit)}"
        return q, args


def local_path_for(row) -> Path:
    regime = "" if row["regime"] == "standard" else f"_{row['regime']}"
    ext = {"pdf": "pdf", "html": "html"}.get(row["format"], "bin")
    name = f"{row['kind']}" + (f"_part{row['part_no']}" if row["part_no"] > 1 else "") + f".{ext}"
    return (SETTINGS.pdf_dir / str(row["year"]) / f"{row['session']}{regime}"
            / row["section_code"] / row["subject_code"] / name)


def inspect_pdf(path: Path) -> dict:
    import pymupdf  # imported lazily: only needed when PDFs are downloaded

    with pymupdf.open(path) as doc:
        chars = sum(len(p.get_text().strip()) for p in doc)
        pages = doc.page_count
    return {"page_count": pages, "text_chars": chars,
            "needs_ocr": int(pages > 0 and chars / pages < OCR_CHARS_PER_PAGE)}


_FRAME = re.compile(r"<frame\b[^>]*\bsrc\s*=\s*[\"']?([^\"'\s>]+)", re.I)


def resolve_frames(http: PoliteSession, url: str, body: bytes, max_depth: int = 3) -> tuple[str, bytes, list[str]]:
    """Follow FrontPage framesets to the content frame.

    Convention observed on every legacy page checked: rows="130,*" with a
    header frame first and the content frame ('bas') last. We take the last
    <frame src>. Returns (final_url, final_body, chain).
    """
    chain = [url]
    for _ in range(max_depth):
        if body[:5] == b"%PDF-":
            break
        text = body.decode("latin-1", errors="replace")
        if "<frameset" not in text.lower():
            break
        srcs = _FRAME.findall(text)
        if not srcs:
            break
        nxt = normalize_url(srcs[-1], url)
        r = http.get(nxt)
        if r.status_code != 200:
            raise FetchError(nxt, r.status_code, f"content frame HTTP {r.status_code}")
        url, body = nxt, r.content
        chain.append(url)
    return url, body, chain


def download(db: Database, http: PoliteSession, sel: Selection) -> int:
    q, args = sel.sql()
    rows = db.conn.execute(q, args).fetchall()
    run = db.start_run("download", {**sel.__dict__, "n_selected": len(rows)})
    log.info("download run %d: %d documents selected", run, len(rows))
    ok = errors = 0
    for i, row in enumerate(rows, 1):
        did, url = row["document_id"], row["url"]
        try:
            r = http.get(url)
        except Exception as e:
            errors += 1
            db.add_issue(run, "download_failed", "error", exam_id=row["exam_id"], document_id=did, url=url,
                         detail=repr(e))
            db.conn.commit()
            continue
        meta = dict(http_status=r.status_code, content_type=r.headers.get("Content-Type"),
                    etag=r.headers.get("ETag"), last_modified=r.headers.get("Last-Modified"),
                    verified_at=utcnow())
        if r.status_code != 200:
            errors += 1
            db.update_document(did, **meta, validation_status="missing")
            db.add_issue(run, f"http_{r.status_code}", "error", exam_id=row["exam_id"], document_id=did, url=url)
            db.conn.commit()
            continue
        body = r.content
        content_url = url
        if row["format"] == "html":
            try:
                content_url, body, chain = resolve_frames(http, url, body)
            except FetchError as e:
                errors += 1
                db.update_document(did, **meta, validation_status="missing")
                db.add_issue(run, "content_frame_missing", "error", exam_id=row["exam_id"], document_id=did,
                             url=url, detail=str(e))
                db.conn.commit()
                continue
            if len(chain) > 1:
                log.debug("frames: %s", " -> ".join(chain))
        is_pdf = body[:5] == b"%PDF-"
        meta["content_url"] = content_url
        meta["content_format"] = "pdf" if is_pdf else ("html" if b"<html" in body[:2000].lower() else "other")
        if row["format"] == "pdf" and not is_pdf:
            errors += 1
            db.update_document(did, **meta, content_length=len(body), validation_status="invalid")
            db.add_issue(run, "not_a_pdf", "error", exam_id=row["exam_id"], document_id=did, url=url,
                         detail=f"first bytes {body[:40]!r}")
            db.conn.commit()
            continue
        path = local_path_for(row)
        if is_pdf and path.suffix != ".pdf":
            path = path.with_suffix(".pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        sha = hashlib.sha256(body).hexdigest()
        fields = dict(meta, content_length=len(body), sha256=sha, downloaded_at=utcnow(),
                      local_path=str(path.relative_to(SETTINGS.data_dir.parent)).replace("\\", "/"),
                      validation_status="ok")
        if is_pdf:
            try:
                fields.update(inspect_pdf(path))
            except Exception as e:  # corrupt PDF: keep the file, flag it
                fields["validation_status"] = "invalid"
                db.add_issue(run, "pdf_unreadable", "error", exam_id=row["exam_id"], document_id=did, url=url,
                             detail=repr(e))
        dup = db.conn.execute("SELECT document_id, url FROM documents WHERE sha256=? AND document_id<>?",
                              (sha, did)).fetchone()
        if dup:
            fields["validation_status"] = "duplicate"
            db.add_issue(run, "duplicate_content", "warning", exam_id=row["exam_id"], document_id=did, url=url,
                         detail=f"same bytes as {dup['url']}")
        db.update_document(did, **fields)
        db.conn.commit()
        ok += 1
        if i % 25 == 0:
            log.info("download progress %d/%d (ok=%d, errors=%d)", i, len(rows), ok, errors)
    db.finish_run(run, "ok" if errors == 0 else "partial", len(rows), errors)
    log.info("download run %d done: ok=%d errors=%d", run, ok, errors)
    return run
