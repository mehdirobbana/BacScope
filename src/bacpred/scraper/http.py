"""A deliberately slow, polite HTTP client.

* one request at a time, with a minimum interval between requests
* retries with exponential backoff on network errors and 5xx / 429
* never retries 4xx other than 429 (a 404 is data, not a transient error)
* never sends anything other than the parameters the site's own UI sends
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from bacpred.config import SETTINGS, Settings

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str):
        super().__init__(f"{url}: {message}")
        self.url = url
        self.status = status


class PoliteSession:
    def __init__(self, settings: Settings = SETTINGS):
        self.s = settings
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": settings.user_agent})
        self._last = 0.0
        self.n_requests = 0

    def _wait(self) -> None:
        delta = time.monotonic() - self._last
        if delta < self.s.min_interval_s:
            time.sleep(self.s.min_interval_s - delta)

    def request(self, method: str, url: str, **kw: Any) -> requests.Response:
        kw.setdefault("timeout", self.s.timeout_s)
        last_exc: Exception | None = None
        for attempt in range(1, self.s.max_retries + 1):
            self._wait()
            self._last = time.monotonic()
            self.n_requests += 1
            try:
                r = self.session.request(method, url, **kw)
            except requests.RequestException as e:
                last_exc = e
                log.warning("%s %s failed (attempt %d/%d): %s", method, url, attempt, self.s.max_retries, e)
            else:
                if r.status_code not in RETRY_STATUS:
                    return r
                last_exc = FetchError(url, r.status_code, f"HTTP {r.status_code}")
                log.warning("%s %s -> HTTP %d (attempt %d/%d)", method, url, r.status_code, attempt, self.s.max_retries)
            time.sleep(min(60, 2 ** attempt * self.s.min_interval_s))
        raise FetchError(url, getattr(last_exc, "status", None), f"gave up after retries: {last_exc}")

    def get(self, url: str, **kw: Any) -> requests.Response:
        return self.request("GET", url, **kw)

    def head(self, url: str, **kw: Any) -> requests.Response:
        kw.setdefault("allow_redirects", True)
        return self.request("HEAD", url, **kw)
