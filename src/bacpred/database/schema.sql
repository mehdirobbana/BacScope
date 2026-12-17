-- =====================================================================
-- Tunisian BAC prediction system — database schema (v1)
--
-- Portability rules (SQLite now, PostgreSQL later):
--   * Natural/text primary keys for exams and documents (deterministic, so a
--     re-run produces identical ids); INTEGER surrogate keys elsewhere.
--   * Timestamps are ISO-8601 UTC TEXT (maps to TIMESTAMPTZ on migration).
--   * Booleans are INTEGER 0/1 with CHECK (maps to BOOLEAN).
--   * No SQLite-only features (no AUTOINCREMENT, no WITHOUT ROWID).
--   * JSON stored as TEXT (maps to JSONB).
-- =====================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------
-- Provenance: every crawl is a run; every listing row we saw is kept raw.
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS crawl_runs (
    run_id        INTEGER PRIMARY KEY,
    source        TEXT NOT NULL,               -- 'catalog_api' | 'legacy_pages' | 'verify' | 'download'
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'ok', 'partial', 'failed')),
    params_json   TEXT,
    n_seen        INTEGER DEFAULT 0,
    n_errors      INTEGER DEFAULT 0,
    tool_version  TEXT,
    notes         TEXT
);

CREATE TABLE IF NOT EXISTS source_records (
    record_id     INTEGER PRIMARY KEY,
    run_id        INTEGER NOT NULL REFERENCES crawl_runs(run_id),
    source        TEXT NOT NULL CHECK (source IN ('catalog_api', 'legacy_page')),
    source_key    TEXT NOT NULL,               -- API row id, or page_url#row/col
    page_url      TEXT,                        -- listing page the record came from
    raw_json      TEXT NOT NULL,               -- exactly what the site returned / what we parsed
    fetched_at    TEXT NOT NULL,
    UNIQUE (run_id, source, source_key)
);

-- ---------------------------------------------------------------------
-- Controlled vocabularies (codes are the site's own catalog codes).
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sections (
    section_code   TEXT PRIMARY KEY,           -- e.g. 'math', 'sciences_ex'
    name_fr        TEXT NOT NULL,
    name_ar        TEXT,
    legacy_prefix  TEXT UNIQUE                 -- letter used in legacy page names (mma.htm -> 'm')
);

CREATE TABLE IF NOT EXISTS subjects (
    subject_code   TEXT PRIMARY KEY,           -- e.g. 'math', 'physique', 'svt'
    name_fr        TEXT NOT NULL,
    name_ar        TEXT
);

-- Legacy page codes (the 'ma' in mma.htm) mapped to catalog subject codes.
-- Kept separate because the mapping is many-to-one and must be verifiable.
CREATE TABLE IF NOT EXISTS subject_aliases (
    alias          TEXT NOT NULL,
    source         TEXT NOT NULL,              -- 'legacy_page_code' | 'legacy_label'
    subject_code   TEXT REFERENCES subjects(subject_code),
    verified       INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1)),
    note           TEXT,
    PRIMARY KEY (alias, source)
);

-- ---------------------------------------------------------------------
-- Core: one row per (year, session, section, subject, regime).
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS exams (
    exam_id          TEXT PRIMARY KEY,         -- '2025_principale_math_math' (+ '_AR' etc.)
    year             INTEGER NOT NULL CHECK (year BETWEEN 1990 AND 2100),
    session          TEXT NOT NULL CHECK (session IN ('principale', 'controle')),
    section_code     TEXT NOT NULL REFERENCES sections(section_code),
    subject_code     TEXT NOT NULL REFERENCES subjects(subject_code),
    regime           TEXT NOT NULL DEFAULT 'standard',  -- 2008 reform: 'NR' new / 'AR' old regime
    duration_minutes INTEGER,                  -- filled from the PDF header in Phase 3
    coefficient      REAL,                     -- filled from the PDF header in Phase 3
    language         TEXT,                     -- 'fr' | 'ar' | 'en' | ... (Phase 3)
    first_seen_run   INTEGER REFERENCES crawl_runs(run_id),
    last_seen_run    INTEGER REFERENCES crawl_runs(run_id),
    notes            TEXT,
    UNIQUE (year, session, section_code, subject_code, regime)
);

-- A document is one file (statement or correction part), unique by URL.
-- Corrections for 1994-2003 are split into several HTML parts, hence part_no.
-- A single file can serve several exams (e.g. the 2009 French paper stored
-- under .../math/francais.pdf is also the sciences and economics paper), so
-- the exam <-> document relation lives in exam_documents.
CREATE TABLE IF NOT EXISTS documents (
    document_id      TEXT PRIMARY KEY,         -- sha1(normalized url)[:16]
    kind             TEXT NOT NULL CHECK (kind IN ('statement', 'correction')),
    part_no          INTEGER NOT NULL DEFAULT 1,
    url              TEXT NOT NULL UNIQUE,     -- normalized absolute URL
    url_raw          TEXT NOT NULL,            -- exactly as found on the site
    url_repaired     INTEGER NOT NULL DEFAULT 0 CHECK (url_repaired IN (0, 1)),
    format           TEXT NOT NULL CHECK (format IN ('pdf', 'html', 'other')),
    found_in_api     INTEGER NOT NULL DEFAULT 0 CHECK (found_in_api IN (0, 1)),
    found_in_legacy  INTEGER NOT NULL DEFAULT 0 CHECK (found_in_legacy IN (0, 1)),
    first_seen_run   INTEGER REFERENCES crawl_runs(run_id),
    last_seen_run    INTEGER REFERENCES crawl_runs(run_id),
    -- remote verification (HEAD/GET)
    http_status      INTEGER,
    content_type     TEXT,
    content_length   INTEGER,
    etag             TEXT,
    last_modified    TEXT,
    verified_at      TEXT,
    -- 1994-2003 "documents" are FrontPage framesets; the real content is the
    -- bottom frame (a PDF or another HTML page). content_url is that target.
    content_url      TEXT,
    content_format   TEXT CHECK (content_format IN ('pdf', 'html', 'other')),
    -- local copy (of the content, not the frameset wrapper)
    local_path       TEXT,
    sha256           TEXT,
    downloaded_at    TEXT,
    -- PDF properties (filled by the downloader's light inspection)
    page_count       INTEGER,
    text_chars       INTEGER,                  -- total characters in the text layer
    needs_ocr        INTEGER CHECK (needs_ocr IN (0, 1)),
    validation_status TEXT NOT NULL DEFAULT 'unverified'
                  CHECK (validation_status IN ('unverified', 'ok', 'missing', 'invalid', 'duplicate'))
);
CREATE INDEX IF NOT EXISTS ix_documents_sha ON documents(sha256);

CREATE TABLE IF NOT EXISTS exam_documents (
    exam_id          TEXT NOT NULL REFERENCES exams(exam_id),
    document_id      TEXT NOT NULL REFERENCES documents(document_id),
    relation         TEXT NOT NULL CHECK (relation IN ('own', 'shared')),
                     -- own:    the file's URL path names this exam's section (or no section in URL)
                     -- shared: a listing assigns another section's file to this exam
    via_api          INTEGER NOT NULL DEFAULT 0 CHECK (via_api IN (0, 1)),
    via_legacy       INTEGER NOT NULL DEFAULT 0 CHECK (via_legacy IN (0, 1)),
    first_seen_run   INTEGER REFERENCES crawl_runs(run_id),
    last_seen_run    INTEGER REFERENCES crawl_runs(run_id),
    PRIMARY KEY (exam_id, document_id)
);
CREATE INDEX IF NOT EXISTS ix_exam_documents_doc ON exam_documents(document_id);

CREATE TABLE IF NOT EXISTS data_quality_issues (
    issue_id      INTEGER PRIMARY KEY,
    run_id        INTEGER REFERENCES crawl_runs(run_id),
    exam_id       TEXT,
    document_id   TEXT,
    url           TEXT,
    issue_type    TEXT NOT NULL,               -- 'year_mismatch', 'unmapped_subject', 'http_404', ...
    severity      TEXT NOT NULL DEFAULT 'warning' CHECK (severity IN ('info', 'warning', 'error')),
    detail        TEXT,
    detected_at   TEXT NOT NULL,
    resolved      INTEGER NOT NULL DEFAULT 0 CHECK (resolved IN (0, 1)),
    UNIQUE (issue_type, url, exam_id)
);

-- ---------------------------------------------------------------------
-- Phase 3 targets (created now so the schema is stable; empty in Phase 1).
-- ---------------------------------------------------------------------

-- Topic taxonomy per subject (and optionally per section, since programmes
-- differ). Hierarchical: chapter -> topic -> subtopic via parent_topic_id.
CREATE TABLE IF NOT EXISTS topics (
    topic_id         INTEGER PRIMARY KEY,
    subject_code     TEXT NOT NULL REFERENCES subjects(subject_code),
    section_code     TEXT REFERENCES sections(section_code),   -- NULL = shared across sections
    parent_topic_id  INTEGER REFERENCES topics(topic_id),
    level            TEXT NOT NULL CHECK (level IN ('chapter', 'topic', 'subtopic')),
    name_fr          TEXT NOT NULL,
    name_ar          TEXT,
    programme_ref    TEXT,                     -- official curriculum reference, if known
    valid_from_year  INTEGER,                  -- curricula change (e.g. 2008 reform)
    valid_to_year    INTEGER
);

CREATE TABLE IF NOT EXISTS exercises (
    exercise_id      INTEGER PRIMARY KEY,
    exam_id          TEXT NOT NULL REFERENCES exams(exam_id),
    document_id      TEXT NOT NULL REFERENCES documents(document_id),   -- the statement file parsed
    exercise_number  INTEGER NOT NULL,
    label_raw        TEXT,                     -- 'Exercice 2', 'Problème', 'التمرين الثاني'
    title            TEXT,
    total_points     REAL,
    page_start       INTEGER,                  -- 1-based page refs into the source document
    page_end         INTEGER,
    text_raw         TEXT,                     -- original language preserved
    extraction_method TEXT,                    -- 'text_layer' | 'ocr' | 'manual'
    validation_status TEXT NOT NULL DEFAULT 'unvalidated'
                  CHECK (validation_status IN ('unvalidated', 'auto_ok', 'manual_ok', 'rejected')),
    UNIQUE (exam_id, exercise_number)
);

CREATE TABLE IF NOT EXISTS questions (
    question_id      INTEGER PRIMARY KEY,
    exercise_id      INTEGER NOT NULL REFERENCES exercises(exercise_id),
    question_number  TEXT NOT NULL,            -- '1', '2.a', 'II.3.b' — kept as text
    parent_question_id INTEGER REFERENCES questions(question_id),
    question_text    TEXT NOT NULL,            -- original French / Arabic text
    language         TEXT,
    points           REAL,
    question_type    TEXT,                     -- 'proof', 'computation', 'mcq', 'true_false', 'essay', ...
    page_start       INTEGER,
    page_end         INTEGER,
    extraction_method TEXT,
    validation_status TEXT NOT NULL DEFAULT 'unvalidated'
                  CHECK (validation_status IN ('unvalidated', 'auto_ok', 'manual_ok', 'rejected')),
    UNIQUE (exercise_id, question_number)
);

-- Many-to-many: a question can touch several topics. Labels from models and
-- from humans are both kept, with confidence, so they can be audited.
CREATE TABLE IF NOT EXISTS question_topics (
    question_id   INTEGER NOT NULL REFERENCES questions(question_id),
    topic_id      INTEGER NOT NULL REFERENCES topics(topic_id),
    assigned_by   TEXT NOT NULL CHECK (assigned_by IN ('manual', 'rule', 'model')),
    confidence    REAL CHECK (confidence BETWEEN 0 AND 1),
    is_primary    INTEGER NOT NULL DEFAULT 0 CHECK (is_primary IN (0, 1)),
    validated     INTEGER NOT NULL DEFAULT 0 CHECK (validated IN (0, 1)),
    PRIMARY KEY (question_id, topic_id, assigned_by)
);

CREATE TABLE IF NOT EXISTS exercise_topics (
    exercise_id   INTEGER NOT NULL REFERENCES exercises(exercise_id),
    topic_id      INTEGER NOT NULL REFERENCES topics(topic_id),
    assigned_by   TEXT NOT NULL CHECK (assigned_by IN ('manual', 'rule', 'model')),
    confidence    REAL CHECK (confidence BETWEEN 0 AND 1),
    PRIMARY KEY (exercise_id, topic_id, assigned_by)
);

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', '1');
