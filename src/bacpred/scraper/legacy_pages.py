"""Parse one legacy per-subject page (e.g. mma.htm).

Table layout (verified on mma.htm):

    | Année (colspan 2) | Principale: Enoncé | Corrigé (≤3 cols) | Contrôle: Enoncé | Corrigé (≤3 cols) |

Each <a> is classified primarily from its URL (session and statement/correction
are explicit in every URL scheme). The row's year label is kept alongside so
URL/row disagreements can be reported (e.g. the 2001 row of mma.htm links a
1999 correction file).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

from bacpred.scraper.urls import UrlInfo, classify_url, normalize_url, repair_href


@dataclass(frozen=True)
class LegacyLink:
    page: str
    row_year_label: str
    row_year: int | None
    col_index: int              # column position after the year cell (0-based, colspan-aware)
    href_raw: str
    url: str
    info: UrlInfo
    repaired: bool = False


_YEAR = re.compile(r"(19|20)\d{2}")


def parse_legacy_page(html: str, page: str, page_url: str) -> list[LegacyLink]:
    soup = BeautifulSoup(html, "lxml")
    out: list[LegacyLink] = []
    for table in soup.find_all("table"):
        if not table.find("th", string=re.compile("Ann", re.I)):
            continue
        body = table.find("tbody") or table
        row_year_label = ""
        for tr in body.find_all("tr", recursive=False):
            tds = tr.find_all("td", recursive=False)
            if not tds:
                continue
            first = tds[0].get_text(" ", strip=True)
            if _YEAR.search(first) and not tds[0].find("a"):
                row_year_label = first      # rows without a year cell inherit it (rowspan)
                data_cells = tds[1:]
            else:
                data_cells = tds
            m = _YEAR.search(row_year_label)
            row_year = int(m.group(0)) if m else None
            col = 0
            for td in data_cells:
                for a in td.find_all("a", href=True):
                    href_raw = a["href"]
                    href, repaired = repair_href(href_raw)
                    if not href.strip() or href.startswith(("mailto:", "#", "javascript:")):
                        continue
                    url = normalize_url(href, page_url)
                    if url == normalize_url(page, page_url):
                        continue        # empty/self link, e.g. tte.htm row 2002
                    out.append(LegacyLink(page, row_year_label, row_year, col, href_raw, url,
                                          classify_url(url), repaired))
                col += int(td.get("colspan", 1) or 1)
    return out
