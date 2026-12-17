"""Collect the 2009+ catalog from get_subjects.php (the site's own search backend).

The endpoint is a DataTables server-side source. We send exactly the
parameters the site's UI sends (draw/start/length + empty filters) and page
through `recordsTotal`. Every page is also saved verbatim under
data/raw/snapshots/<run>/ so the crawl can be re-parsed without re-fetching.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from bacpred.config import SETTINGS
from bacpred.scraper.http import PoliteSession

log = logging.getLogger(__name__)

ENDPOINT = "get_subjects.php"


def iter_catalog(http: PoliteSession, snapshot_dir: Path | None = None,
                 page_size: int = SETTINGS.api_page_size, limit: int | None = None) -> Iterator[dict]:
    start, total, page = 0, None, 0
    while total is None or start < total:
        params = {"draw": page + 1, "start": start, "length": page_size,
                  "annee": "", "section": "", "matiere": "", "type": ""}
        r = http.get(SETTINGS.base_url + ENDPOINT, params=params)
        r.raise_for_status()
        payload = r.json()
        if "error" in payload:
            raise RuntimeError(f"catalog endpoint error at start={start}: {payload['error'][:200]}")
        if snapshot_dir is not None:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            (snapshot_dir / f"catalog_{start:06d}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if total is None:
            total = int(payload["recordsTotal"])
            log.info("catalog reports %d records", total)
        rows = payload.get("data", [])
        if not rows:
            log.warning("empty page at start=%d before reaching total=%d", start, total)
            break
        for row in rows:
            yield row
        start += len(rows)
        page += 1
        if page % 10 == 0:
            log.info("catalog progress %d/%d", start, total)
        if limit is not None and start >= limit:
            log.info("stopping early at limit=%d", limit)
            break


def blank(value: object) -> bool:
    return value is None or str(value).strip().lower() in {"", "vide", "null"}
