"""Coverage and data-quality summary of what has been collected (facts only, no estimates)."""

from __future__ import annotations

from bacpred.database.db import Database

QUERIES = {
    "Totals": """
        SELECT (SELECT COUNT(*) FROM exams) AS exams,
               (SELECT COUNT(*) FROM documents) AS documents,
               (SELECT COUNT(*) FROM documents WHERE kind='statement') AS statements,
               (SELECT COUNT(*) FROM documents WHERE kind='correction') AS corrections,
               (SELECT MIN(year) FROM exams) AS first_year,
               (SELECT MAX(year) FROM exams) AS last_year""",
    "Exams per year and session": """
        SELECT year, SUM(session='principale') AS principale, SUM(session='controle') AS controle,
               COUNT(*) AS total
        FROM exams GROUP BY year ORDER BY year""",
    "Exams per section": """
        SELECT section_code, COUNT(*) AS exams, MIN(year) AS first, MAX(year) AS last
        FROM exams GROUP BY section_code ORDER BY exams DESC""",
    "Exams per subject": """
        SELECT subject_code, COUNT(*) AS exams, COUNT(DISTINCT section_code) AS sections,
               MIN(year) AS first, MAX(year) AS last
        FROM exams GROUP BY subject_code ORDER BY exams DESC""",
    "Statement / correction availability by year": """
        SELECT e.year, COUNT(DISTINCT e.exam_id) AS exams,
               COUNT(DISTINCT CASE WHEN d.kind='statement' THEN e.exam_id END) AS with_statement,
               COUNT(DISTINCT CASE WHEN d.kind='correction' THEN e.exam_id END) AS with_correction,
               SUM(d.format='html') AS html_docs
        FROM exams e JOIN exam_documents ed USING (exam_id) JOIN documents d USING (document_id)
        GROUP BY e.year ORDER BY e.year""",
    "Document formats": "SELECT format, kind, COUNT(*) n FROM documents GROUP BY 1, 2",
    "Source agreement (documents)": """
        SELECT found_in_api AS api, found_in_legacy AS legacy, COUNT(*) n
        FROM documents GROUP BY 1, 2""",
    "Exam-document relations": """
        SELECT relation, COUNT(*) links, COUNT(DISTINCT document_id) docs
        FROM exam_documents GROUP BY relation""",
    "Collection runs": """
        SELECT run_id, source, status, n_seen, n_errors, started_at, notes FROM crawl_runs
        ORDER BY run_id DESC LIMIT 8""",
    "Data-quality issues": """
        SELECT issue_type, severity, COUNT(*) n FROM data_quality_issues
        WHERE resolved=0 GROUP BY 1, 2 ORDER BY n DESC""",
    "Downloaded documents": """
        SELECT validation_status, COUNT(*) n, SUM(needs_ocr) AS needs_ocr,
               SUM(needs_ocr=0) AS has_text_layer
        FROM documents WHERE downloaded_at IS NOT NULL GROUP BY 1""",
}


def _print_table(title: str, rows) -> None:
    print(f"\n## {title}")
    if not rows:
        print("(none)")
        return
    cols = rows[0].keys()
    data = [[("" if r[c] is None else str(r[c])) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in data)) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for row in data:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def print_report(db: Database) -> None:
    for title, q in QUERIES.items():
        _print_table(title, db.conn.execute(q).fetchall())
