"""Command-line entry point.

    python -m bacpred.cli index                    # homepage vocabularies + legacy grid
    python -m bacpred.cli catalog [--limit N]      # 2009+ catalog via get_subjects.php
    python -m bacpred.cli legacy [--pages mma.htm] # per-subject archive pages (1994+)
    python -m bacpred.cli collect                  # index + catalog + legacy
    python -m bacpred.cli download --section math --subject math --kind statement
    python -m bacpred.cli report                   # coverage + data-quality summary
"""

from __future__ import annotations

import argparse
import logging
import sys

from bacpred.config import SETTINGS
from bacpred.database.db import Database
from bacpred.scraper import collector
from bacpred.scraper.downloader import Selection, download
from bacpred.scraper.http import PoliteSession


def setup_logging(verbose: bool) -> None:
    log_dir = SETTINGS.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO, format=fmt,
        handlers=[logging.StreamHandler(sys.stderr),
                  logging.FileHandler(log_dir / "collector.log", encoding="utf-8")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _csv(v: str | None, cast=str):
    return [cast(x) for x in v.split(",")] if v else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bacpred")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    c = sub.add_parser("catalog"); c.add_argument("--limit", type=int)
    lg = sub.add_parser("legacy"); lg.add_argument("--pages", help="comma-separated, e.g. mma.htm,msp.htm")
    sub.add_parser("collect")
    d = sub.add_parser("download")
    d.add_argument("--year"); d.add_argument("--section"); d.add_argument("--subject")
    d.add_argument("--kind", help="statement,correction"); d.add_argument("--session")
    d.add_argument("--limit", type=int); d.add_argument("--redownload", action="store_true")
    sub.add_parser("report")
    a = p.parse_args(argv)

    setup_logging(a.verbose)
    db = Database(SETTINGS.db_path)
    http = PoliteSession()
    try:
        if a.cmd == "index":
            collector.sync_site_index(db, http)
        elif a.cmd == "catalog":
            collector.sync_site_index(db, http)
            collector.collect_catalog(db, http, limit=a.limit)
        elif a.cmd == "legacy":
            idx = collector.sync_site_index(db, http)
            collector.collect_legacy(db, http, idx, _csv(a.pages))
        elif a.cmd == "collect":
            idx = collector.sync_site_index(db, http)
            collector.collect_catalog(db, http)
            collector.collect_legacy(db, http, idx)
        elif a.cmd == "download":
            sel = Selection(years=_csv(a.year, int), sections=_csv(a.section), subjects=_csv(a.subject),
                            kinds=_csv(a.kind), sessions=_csv(a.session), limit=a.limit,
                            redownload=a.redownload)
            download(db, http, sel)
        elif a.cmd == "report":
            from bacpred.reports.coverage import print_report
            print_report(db)
    finally:
        logging.getLogger(__name__).info("HTTP requests this run: %d", http.n_requests)
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
