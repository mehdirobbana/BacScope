"""Central configuration. Everything tunable lives here or in env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

TOOL_VERSION = "0.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # The site's TLS certificate was expired when this project started
    # (2026-12-17). We use plain HTTP rather than silently disabling
    # certificate verification; integrity of every downloaded file is
    # recorded with SHA-256 instead. Switch back to https once it is fixed.
    base_url: str = os.environ.get("BAC_BASE_URL", "http://www.bacweb.tn/")
    user_agent: str = os.environ.get(
        "BAC_USER_AGENT", f"bac-research-collector/{TOOL_VERSION} (academic, non-commercial)"
    )
    # Politeness: one request at a time, at least this many seconds apart.
    min_interval_s: float = float(os.environ.get("BAC_MIN_INTERVAL", "1.5"))
    timeout_s: float = float(os.environ.get("BAC_TIMEOUT", "90"))
    max_retries: int = 4
    # The catalog endpoint is slow on big pages; 100 rows per call is a good trade-off.
    api_page_size: int = 100

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def pdf_dir(self) -> Path:
        return self.raw_dir / "documents"

    @property
    def snapshot_dir(self) -> Path:
        return self.raw_dir / "snapshots"

    @property
    def db_path(self) -> Path:
        return Path(os.environ.get("BAC_DB", self.data_dir / "database" / "bac.db"))


SETTINGS = Settings()
