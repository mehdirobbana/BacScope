"""Orchestration: turn raw listings into exams + documents with provenance."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from bacpred.config import SETTINGS
from bacpred.database.db import Database
from bacpred.scraper.catalog_api import blank, iter_catalog
from bacpred.scraper.http import PoliteSession
from bacpred.scraper.legacy_pages import parse_legacy_page
from bacpred.scraper.site_index import SiteIndex, fold, parse_homepage
from bacpred.scraper.urls import classify_url, document_id, normalize_url, subject_from_stem

log = logging.getLogger(__name__)

# Section used for optional subjects whose single paper is shared by all
# sections (languages, music, arts, theatre) when no section can be read from
# the URL. Not a real BAC section — documented in docs/site_analysis.md.
SHARED_SECTION = "toutes_sections"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------
def sync_site_index(db: Database, http: PoliteSession) -> SiteIndex:
    r = http.get(SETTINGS.base_url)
    r.raise_for_status()
    r.encoding = "utf-8"
    snap = SETTINGS.snapshot_dir / "homepage"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / f"index_{_stamp()}.html").write_text(r.text, encoding="utf-8")

    idx = parse_homepage(r.text)
    with db.tx():
        for code, label in idx.sections.items():
            db.upsert_section(code, label)
        db.upsert_section(SHARED_SECTION, "Toutes sections (matière optionnelle commune)")
        for code, label in idx.subjects.items():
            db.upsert_subject(code, label)
        prefixes: dict[str, set[str]] = {}
        for cell in idx.legacy_cells:
            stem = cell.page.rsplit(".", 1)[0]
            if cell.section_code and not cell.shared_across_sections:
                prefixes.setdefault(cell.section_code, set()).add(stem[0])
            subj = cell.subject_code
            if subj is None:
                # Subject present in the legacy grid but not in the search filters
                # (e.g. 'Arts & Plastiques'). Create a code from the label, flagged unverified.
                subj = fold(cell.subject_label).replace(" ", "_")
                db.upsert_subject(subj, cell.subject_label)
            db.upsert_alias(cell.page, "legacy_page", subj, verified=cell.subject_code is not None,
                            note=f"{cell.subject_label} / {cell.section_label}")
        for sec, pre in prefixes.items():
            if len(pre) == 1:
                db.upsert_section(sec, idx.sections[sec], pre.pop())
    log.info("site index: %d years (%d-%d), %d sections, %d subjects, %d legacy cells",
             len(idx.years), idx.years[0], idx.years[-1], len(idx.sections), len(idx.subjects),
             len(idx.legacy_cells))
    return idx


# ---------------------------------------------------------------------------
def collect_catalog(db: Database, http: PoliteSession, limit: int | None = None) -> int:
    run = db.start_run("catalog_api", {"limit": limit, "page_size": SETTINGS.api_page_size})
    snap = SETTINGS.snapshot_dir / f"catalog_run{run}_{_stamp()}"
    seen = errors = placeholders = 0
    sections, subjects = db.known_sections(), db.known_subjects()
    try:
        for row in iter_catalog(http, snap, limit=limit):
            seen += 1
            db.add_source_record(run, "catalog_api", str(row.get("id")), ENDPOINT_URL, row)
            try:
                if not _ingest_catalog_row(db, run, row, sections, subjects):
                    placeholders += 1
            except (KeyError, ValueError) as e:
                errors += 1
                db.add_issue(run, "unparseable_catalog_row", "error", url=str(row.get("sujet")),
                             detail=f"id={row.get('id')}: {e}")
            if seen % 500 == 0:
                db.conn.commit()
        db.conn.commit()
        db.finish_run(run, "ok" if errors == 0 else "partial", seen, errors,
                      notes=f"{placeholders} placeholder rows (sujet=corrige='vide') skipped")
    except Exception as e:
        db.conn.commit()
        db.finish_run(run, "failed", seen, errors + 1, notes=repr(e))
        raise
    log.info("catalog run %d: %d rows (%d placeholders skipped), %d errors", run, seen, placeholders, errors)
    return run


ENDPOINT_URL = SETTINGS.base_url + "get_subjects.php"


def _ingest_catalog_row(db: Database, run: int, row: dict, sections: set[str], subjects: set[str]) -> bool:
    """Returns False for placeholder rows.

    The catalog enumerates every (section x subject x session) cell for each
    year and marks non-existent papers with sujet='vide'. Such a row is NOT
    evidence that an exam exists (nor that it does not) — it is stored in
    source_records only and creates no exam.
    """
    if blank(row.get("sujet")) and blank(row.get("corrige")):
        return False
    year = int(row["annee"])
    session = str(row["type"]).strip().lower()
    section = str(row["section"]).strip()
    subject = str(row["matiere"]).strip()
    if session not in {"principale", "controle"}:
        raise ValueError(f"unknown session {session!r}")
    if section not in sections:
        db.upsert_section(section, section)
        sections.add(section)
        db.add_issue(run, "unknown_section_code", "warning", detail=section)
    if subject not in subjects:
        db.upsert_subject(subject, subject)
        subjects.add(subject)
        db.add_issue(run, "unknown_subject_code", "warning", detail=subject)
    eid = db.upsert_exam(run, year, session, section, subject)
    if blank(row.get("sujet")):
        db.add_issue(run, "correction_without_statement", "warning", exam_id=eid, detail=f"id={row['id']}")

    for field, kind in (("sujet", "statement"), ("corrige", "correction")):
        raw = row.get(field)
        if blank(raw):
            continue
        url = normalize_url(str(raw), SETTINGS.base_url)
        info = classify_url(url)
        did = document_id(url)
        db.upsert_document(run, doc_id=did, kind=kind, part_no=1, url=url, url_raw=str(raw),
                           fmt=info.fmt, from_api=True, from_legacy=False)
        relation = "shared" if info.section_dir and info.section_dir != section else "own"
        db.link(run, eid, did, relation, via_api=True, via_legacy=False)
        if info.scheme == "unknown":
            db.add_issue(run, "unrecognized_url_scheme", "info", exam_id=eid, document_id=did, url=url)
            continue
        if info.year != year or info.session != session or info.kind != kind:
            db.add_issue(run, "catalog_url_mismatch", "warning", exam_id=eid, document_id=did, url=url,
                         detail=f"row says {year}/{session}/{kind}; url says {info.year}/{info.session}/{info.kind}")
        stem_subject = subject_from_stem(info.subject_file)
        if stem_subject != subject:
            db.add_issue(run, "catalog_filename_mismatch", "warning", exam_id=eid, document_id=did, url=url,
                         detail=f"row subject={subject}; file name={info.subject_file!r}")

    extra = {k: row.get(k) for k in ("exercice1", "exercice2", "probleme") if not blank(row.get(k))}
    if extra:
        db.add_issue(run, "catalog_exercise_fields_present", "info", exam_id=eid, detail=str(extra)[:500])
    return True


# ---------------------------------------------------------------------------
def collect_legacy(db: Database, http: PoliteSession, idx: SiteIndex, pages: list[str] | None = None) -> int:
    run = db.start_run("legacy_pages", {"pages": pages})
    snap = SETTINGS.snapshot_dir / f"legacy_run{run}_{_stamp()}"
    snap.mkdir(parents=True, exist_ok=True)
    by_page = idx.legacy_pages()
    targets = pages or sorted(by_page)
    seen = errors = 0
    sections, subjects = db.known_sections(), db.known_subjects()
    for page in targets:
        cells = by_page.get(page)
        if not cells:
            log.warning("page %s is not in the homepage grid; skipping", page)
            continue
        page_url = normalize_url(page, SETTINGS.base_url)
        try:
            r = http.get(page_url)
        except Exception as e:  # network failure on one page must not kill the run
            errors += 1
            db.add_issue(run, "legacy_page_fetch_failed", "error", url=page_url, detail=repr(e))
            continue
        if r.status_code != 200:
            errors += 1
            db.add_issue(run, "legacy_page_http_error", "error", url=page_url, detail=f"HTTP {r.status_code}")
            continue
        r.encoding = "utf-8"
        (snap / page).write_text(r.text, encoding="utf-8")
        links = parse_legacy_page(r.text, page, page_url)
        log.info("%s: %d document links", page, len(links))
        subject = db.conn.execute("SELECT subject_code FROM subject_aliases WHERE alias=? AND source='legacy_page'",
                                  (page,)).fetchone()[0]
        shared = cells[0].shared_across_sections
        page_section = None if shared else cells[0].section_code
        for ln in links:
            seen += 1
            info = ln.info
            db.add_source_record(run, "legacy_page", f"{page}#{seen}", page_url,
                                 {"row": ln.row_year_label, "col": ln.col_index, "href": ln.href_raw})
            if info.scheme == "unknown" or info.year is None:
                db.add_issue(run, "unrecognized_url_scheme", "warning", url=ln.url,
                             detail=f"{page} row={ln.row_year_label!r} href={ln.href_raw}")
                continue
            if ln.repaired:
                db.add_issue(run, "malformed_href_repaired", "info", url=ln.url,
                             detail=f"{page}: raw href {ln.href_raw!r}")
            if ln.row_year is not None and ln.row_year != info.year:
                # The site shows this file under a different year than its path says.
                # The path is self-describing, so the file is stored under the URL's
                # year — and flagged, never silently re-labelled.
                db.add_issue(run, "year_mismatch_row_vs_url", "warning", url=ln.url,
                             detail=f"{page}: row {ln.row_year} links file of year {info.year}")
            did = document_id(ln.url)
            db.upsert_document(run, doc_id=did, kind=info.kind, part_no=info.part_no, url=ln.url,
                               url_raw=ln.href_raw, fmt=info.fmt, from_api=False, from_legacy=True,
                               repaired=ln.repaired)
            url_section = info.section_dir if info.section_dir in sections else None
            url_subject = subject_from_stem(info.subject_file) if info.scheme != "legacy" else None

            # Subject check (2007+ URLs name the subject): a page that links another
            # subject's file is a site error. Do not attach it to the page's exam.
            if url_subject in subjects and url_subject != subject:
                db.add_issue(run, "legacy_subject_mismatch", "warning", url=ln.url,
                             detail=f"{page} ({subject}) links a {url_subject} file")
                if url_section:
                    eid = db.upsert_exam(run, info.year, info.session, url_section, url_subject, info.regime)
                    db.link(run, eid, did, "own", via_api=False, via_legacy=True)
                continue

            section = page_section or url_section or SHARED_SECTION
            relation = "shared" if url_section and url_section != section else "own"
            eid = db.upsert_exam(run, info.year, info.session, section, subject, info.regime)
            db.link(run, eid, did, relation, via_api=False, via_legacy=True)
            if relation == "shared":
                # The file also belongs to the section named in its own path.
                owner = db.upsert_exam(run, info.year, info.session, url_section, subject, info.regime)
                db.link(run, owner, did, "own", via_api=False, via_legacy=True)
        db.conn.commit()
    db.finish_run(run, "ok" if errors == 0 else "partial", seen, errors)
    log.info("legacy run %d: %d links from %d pages, %d errors", run, seen, len(targets), errors)
    return run
