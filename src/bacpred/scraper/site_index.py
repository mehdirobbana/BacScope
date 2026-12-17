"""Parse the bacweb.tn homepage: filter vocabularies and the legacy archive grid.

The homepage carries two things we rely on:
  1. The <select> filters of the search UI -> authoritative section and subject
     codes with their French labels (used by get_subjects.php).
  2. The "Archives des Sujets Bac 1994-2008" grid -> one static page per
     (subject, section) cell, e.g. mma.htm = Mathematics / section Math.
     Optional subjects (languages, music, arts, theatre) share one page for all
     sections.

Vocabularies are read from the live page instead of being hard-coded, so a
site change shows up as a diff in the database rather than as wrong data.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from bs4 import BeautifulSoup


@dataclass(frozen=True)
class LegacyCell:
    page: str               # 'mma.htm'
    subject_label: str      # 'Mathématiques'
    section_label: str      # 'Sciences Expérimentales'
    section_code: str | None
    subject_code: str | None
    shared_across_sections: bool


@dataclass
class SiteIndex:
    years: list[int]
    sections: dict[str, str]          # code -> French label
    subjects: dict[str, str]          # code -> French label
    sessions: dict[str, str]
    legacy_cells: list[LegacyCell]

    def legacy_pages(self) -> dict[str, list[LegacyCell]]:
        out: dict[str, list[LegacyCell]] = {}
        for c in self.legacy_cells:
            out.setdefault(c.page, []).append(c)
        return out


def fold(text: str) -> str:
    """Accent/case-insensitive key for matching labels."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _options(soup: BeautifulSoup, select_id: str) -> dict[str, str]:
    sel = soup.find("select", id=select_id)
    if sel is None:
        raise ValueError(f"homepage has no <select id={select_id!r}> — site layout changed?")
    return {o["value"]: o.get_text(strip=True) for o in sel.find_all("option") if o.get("value")}


def parse_homepage(html: str) -> SiteIndex:
    soup = BeautifulSoup(html, "lxml")
    years = sorted(int(y) for y in _options(soup, "annee"))
    sections = _options(soup, "section")
    subjects = _options(soup, "matiere")
    sessions = _options(soup, "type")

    sec_by_label = {fold(v): k for k, v in sections.items()}
    subj_by_label = {fold(v): k for k, v in subjects.items()}

    h1 = next((h for h in soup.find_all("h1") if "Archives" in h.get_text()), None)
    if h1 is None:
        raise ValueError("legacy archive grid not found on homepage")
    table = h1.find_next("table")
    headers = [th.get_text(" ", strip=True) for th in table.find("thead").find_all("th")][1:]

    cells: list[LegacyCell] = []
    for tr in table.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        subj_label = tds[0].get_text(" ", strip=True)
        hrefs = [(a["href"] if (a := td.find("a")) else None) for td in tds[1:]]
        distinct = {h for h in hrefs if h}
        shared = len(distinct) == 1 and sum(1 for h in hrefs if h) > 1
        for sec_label, href in zip(headers, hrefs):
            if not href:
                continue
            cells.append(LegacyCell(
                page=href,
                subject_label=subj_label,
                section_label=sec_label,
                section_code=sec_by_label.get(fold(sec_label)),
                subject_code=subj_by_label.get(fold(subj_label)),
                shared_across_sections=shared,
            ))
    return SiteIndex(years, sections, subjects, sessions, cells)
