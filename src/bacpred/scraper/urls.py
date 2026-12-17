"""URL normalization and classification for bacweb.tn document links.

Observed URL schemes (verified on 2026-12-17, see docs/site_analysis.md):

  2009+   bac/{year}/{session}/{section}/{subject}.pdf          statement
          bac/{year}/{session}/{section}/{subject}_c.pdf        correction
  2008    bac/{session}2008/{NR|AR}/{section}/{subject}[_c].pdf (reform year: new/old regime)
  2007    bac/{session}2007/{section}/{subject}[_c].pdf
  1994-06 {sec}/{subjectdir}/{year}/{session}/{enonce|corrige}/{file}.(pdf|htm)
          1994-2003 are mostly HTML pages; corrections split into parts ...pc1/pc2/pc3.htm

Session, document kind and (usually) year can be read from every scheme, so the
URL is our primary classifier. Year is cross-checked against the row label of
the listing page; disagreements are recorded as data-quality issues, not fixed
silently.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

CANONICAL_HOST = "www.bacweb.tn"

# File stems that differ from the catalog subject code, verified by comparing
# every catalog row's `matiere` with its file name (2026-12-17 crawl).
FILE_STEM_ALIASES = {"hist": "histoire", "musique": "musicale"}

_HREF_JUNK = re.compile(r'^\s*href\s*=\s*(?:"|%22)?(.*?)(?:"|%22)?\s*$', re.I)


def repair_href(href: str) -> tuple[str, bool]:
    """Fix hrefs like 'href="economiegestion/..."' that leaked into the attribute value."""
    m = _HREF_JUNK.match(href)
    if m and m.group(1):
        return m.group(1), True
    return href, False


def subject_from_stem(stem: str | None) -> str | None:
    return None if stem is None else FILE_STEM_ALIASES.get(stem, stem)


def normalize_url(href: str, base: str) -> str:
    """Absolute, http, canonical host, collapsed duplicate slashes, no fragment."""
    absolute = urljoin(base, href.strip())
    parts = urlsplit(absolute)
    host = parts.netloc.lower()
    if host in {"bacweb.tn", "www.bacweb.tn"}:
        host = CANONICAL_HOST
    path = re.sub(r"/{2,}", "/", parts.path)
    return urlunsplit(("http", host, path, parts.query, ""))


def document_id(normalized_url: str) -> str:
    return hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class UrlInfo:
    scheme: str                 # 'modern' | 'y2008' | 'y2007' | 'legacy' | 'unknown'
    year: int | None
    session: str | None         # 'principale' | 'controle'
    kind: str | None            # 'statement' | 'correction'
    section_dir: str | None     # section code as it appears in the URL (modern schemes)
    subject_file: str | None    # file stem without _c
    regime: str                 # 'standard' | 'NR' | 'AR'
    part_no: int
    fmt: str                    # 'pdf' | 'html' | 'other'


_MODERN = re.compile(r"/bac/(\d{4})/(principale|controle)/([^/]+)/([^/]+?)(_c)?\.(pdf|html?)$", re.I)
_Y2008 = re.compile(r"/bac/(principale|controle)(2008)/(NR|AR)/([^/]+)/([^/]+?)(_c)?\.(pdf|html?)$", re.I)
_Y2007 = re.compile(r"/bac/(principale|controle)(\d{4})/([^/]+)/([^/]+?)(_c)?\.(pdf|html?)$", re.I)
_LEGACY = re.compile(r"/(\d{4})/(principale|controle)/(enonce|corrige)/([^/]+)\.(pdf|html?)$", re.I)
_PART = re.compile(r"c(\d)\.html?$", re.I)   # mma03pc2.htm -> part 2


def _fmt(ext: str) -> str:
    ext = ext.lower()
    return "pdf" if ext == "pdf" else "html" if ext.startswith("htm") else "other"


def classify_url(url: str) -> UrlInfo:
    path = urlsplit(url).path
    if m := _MODERN.search(path):
        y, sess, sec, subj, c, ext = m.groups()
        return UrlInfo("modern", int(y), sess.lower(), "correction" if c else "statement",
                       sec, subj, "standard", 1, _fmt(ext))
    if m := _Y2008.search(path):
        sess, y, reg, sec, subj, c, ext = m.groups()
        return UrlInfo("y2008", int(y), sess.lower(), "correction" if c else "statement",
                       sec, subj, reg.upper(), 1, _fmt(ext))
    if m := _Y2007.search(path):
        sess, y, sec, subj, c, ext = m.groups()
        return UrlInfo("y2007", int(y), sess.lower(), "correction" if c else "statement",
                       sec, subj, "standard", 1, _fmt(ext))
    if m := _LEGACY.search(path):
        y, sess, kind, stem, ext = m.groups()
        kind = "correction" if kind.lower() == "corrige" else "statement"
        part = 1
        if kind == "correction" and (pm := _PART.search(path)):
            part = int(pm.group(1))
        return UrlInfo("legacy", int(y), sess.lower(), kind, None, stem, "standard", part, _fmt(ext))
    ext = path.rsplit(".", 1)[-1] if "." in path else ""
    return UrlInfo("unknown", None, None, None, None, None, "standard", 1, _fmt(ext))
