# BacScope

Research project: what can 19 years of Tunisian BAC exams tell us about the next one?
First case study: **Philosophy for the scientific sections (Math, Sciences exp., Info)** → [reports/philo_2027.md](reports/philo_2027.md).

> **Status: first try (v0.1) — small data, freestyle.**
> This version is an exploratory first pass: 19 papers, 95 items, and a topic taxonomy built
> freestyle from the papers themselves rather than from the official curriculum. Tags were made
> by one reader without a second reviewer, and the models are compared on only 11 test years.
> The numbers are a starting point, not reliable predictions.
>
> **Next version:** rebuild the taxonomy from the official programme and course resources for
> each chapter, re-tag the papers against it, and redo the models with that cleaner data.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Collect the exam catalog from bacweb.tn (≈140 polite requests) | `python -m bacpred.cli collect` | `data/database/bac.db` (SQLite) |
| 2. Coverage / data-quality summary | `python -m bacpred.cli report` | stdout |
| 3. Download selected papers (SHA-256, OCR need detected) | `python -m bacpred.cli download --section math,sciences_ex,informatique --subject philo --kind statement` | `data/raw/documents/` |
| 4. Tag items (manual, from the scanned papers) | edit `data/processed/philo_items.csv` | 95 items, 15 concepts |
| 5. Evaluate models + 2027 estimates | `python -m bacpred.models.philo` | `reports/philo_2027_*.csv/json` |

Setup: Python ≥ 3.12, `pip install -e . scikit-learn lightgbm pandas`, run commands from the project root with `src` on the path (the editable install does this).

## What the site looks like (verified 2026-12-17)

* ~3,400 real exams, 1994–2026, 7 sections, ~28 subjects, main + resit sessions. The search API returns 6,283 rows, of which 4,094 are empty placeholders ("vide") — they are not treated as exams.
* One file can serve several sections (shared papers) → `exam_documents` link table.
* 1994–2003 documents are FrontPage framesets around the real PDF/HTML; the downloader follows them.
* Most PDFs (2004+) are scanned images with no text layer; OCR or manual reading is required.
* Site errors are logged in `data_quality_issues` rather than silently fixed (wrong-year links, 404s, mislabelled files).

## Layout

```
src/bacpred/
  scraper/    http (rate-limited), catalog API, legacy pages, URL rules, downloader
  database/   schema.sql (SQLite now, PostgreSQL-ready), repository
  models/     philo.py — features, rolling-origin evaluation, forecasts
  reports/    coverage report
data/processed/  philo_taxonomy.csv, philo_items.csv (the labelled dataset)
reports/         philo_2027.md + generated CSV/JSON
```
