"""Philosophy, BAC Informatique — chapter probability models (BacScope v0.3).

Predictions are made ONLY for the 5 official programme chapters:
    الإنية والغيرية · الخصوصية والكونية · النمذجة · الدولة · الخير والسعادة

Data (data/processed/):
  philo_papers.csv    which paper the Informatique section sat each year, with the evidence
  philo_items.csv     5 items per paper (ex1, ex2, text, essay1, essay2), tagged with a chapter
  philo_chapters.csv  the 5 official chapters

Questions answered for the next exam:
  1. P(chapter appears anywhere in the paper)
  2. P(chapter is the 6-point text analysis)

Every method is back-tested rolling-origin: to score year t, only years < t are used.
No exam ever predicts itself.

    python -m bacpred.models.philo        # evaluation + forecast + reports/philo_<year>.md + figure
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from bacpred.config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "reports"
FIG = OUT / "figures"

SECTION = "informatique"
# False: use every paper the Informatique section sat, including the 3 years where the
#        site's Informatique link is broken (2016, 2024: 404; 2021: serves the 2020 paper)
#        and the paper header proves the section took it.
# True:  use only years with a working Informatique file on bacweb.tn.
STRICT_INFO_LINKS = False

THEMES = ["SO", "ID", "SC", "ET", "PO"]
TEST_YEARS = list(range(2016, 2027))
MIN_HISTORY = 3            # a training row needs >= 3 earlier papers
HALF_LIFE = 4.0            # years, for recency weighting
VERSION = "v0.3"


# --------------------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    items = pd.read_csv(DATA / "philo_items.csv")
    chapters = pd.read_csv(DATA / "philo_chapters.csv")
    papers = pd.read_csv(DATA / "philo_papers.csv")
    papers = papers[papers.section == SECTION]
    if STRICT_INFO_LINKS:
        papers = papers[papers.evidence == "info_link"]
    if set(items.theme) - set(chapters.theme):
        raise ValueError("items tagged with a chapter that is not in philo_chapters.csv")
    items = items[items.year.isin(papers.year)].copy()
    missing = set(papers.year) - set(items.year)
    if missing:
        raise ValueError(f"papers listed but not tagged: {sorted(missing)}")
    n = items.groupby("year").slot.count()
    if (n != 5).any():
        raise ValueError(f"years without exactly 5 items: {n[n != 5].to_dict()}")
    return items, chapters, papers


def recency_weights(t: int, years) -> np.ndarray:
    return 0.5 ** ((t - 1 - np.asarray(years)) / HALF_LIFE)


# --------------------------------------------------------------------------- 1. chapter appears
def appear_probs(items: pd.DataFrame, t: int) -> dict[str, float]:
    """Recency-weighted share of past papers containing the chapter, shrunk toward 50%
    with one pseudo-paper so a short history never gives exactly 0% or 100%."""
    hist = items[items.year < t]
    years = sorted(hist.year.unique())
    w = recency_weights(t, years)
    out = {}
    for th in THEMES:
        x = np.array([int(((hist.year == y) & (hist.theme == th)).any()) for y in years])
        out[th] = float((w * x).sum() + 0.5) / (w.sum() + 1.0)
    return out


def flat_appear_rate(items: pd.DataFrame, t: int) -> float:
    """Share of all (past paper, chapter) pairs where the chapter appeared — one % for every chapter."""
    hist = items[items.year < t]
    return float(np.mean([((hist.year == y) & (hist.theme == th)).any()
                          for y in hist.year.unique() for th in THEMES]))


def evaluate_appear(items: pd.DataFrame) -> pd.DataFrame:
    """Brier score (lower = better) of the recency method vs. one flat % for every chapter."""
    rows = []
    years = sorted(items.year.unique())
    for t in [y for y in TEST_YEARS if y in years]:
        base = flat_appear_rate(items, t)
        p = appear_probs(items, t)
        for th in THEMES:
            yv = int(((items.year == t) & (items.theme == th)).any())
            rows.append({"recency_weighted": (p[th] - yv) ** 2, "flat_rate": (base - yv) ** 2})
    return pd.DataFrame(rows).mean().to_frame("brier")


# --------------------------------------------------------------------------- 2. text chapter
def text_features(items: pd.DataFrame, t: int) -> pd.DataFrame:
    """One row per chapter for predicting the text chapter of year t (years < t only)."""
    hist = items[items.year < t]
    years = sorted(hist.year.unique())
    seq = hist[hist.slot == "text"].set_index("year").theme
    n = len(years)
    rows = []
    for th in THEMES:
        txt_years = [y for y in years if seq.get(y) == th]
        rows.append({
            "year": t, "theme": th,
            "text_rate": (len(txt_years) + 1) / (n + 5),                       # Laplace over 5 chapters
            "text_last_year": int(bool(years) and seq.get(years[-1]) == th),
            "years_since_text": min((t - max(txt_years)) if txt_years else 10, 10),
            "appear_rate": hist[hist.theme == th].year.nunique() / max(n, 1),
            "y": int(items[(items.year == t) & (items.slot == "text")].theme.eq(th).any())
            if t in set(items.year) else np.nan,
        })
    return pd.DataFrame(rows)


TEXT_FEATURES = ["text_rate", "text_last_year", "years_since_text", "appear_rate"]
TEXT_METHODS = {
    "uniform": "Pure guess (20% each)",
    "frequency": "Frequency (how often each chapter was the text)",
    "no_repeat": "Frequency + last year's text chapter rarely returns",
    "logistic": "Logistic regression (machine learning)",
}


def text_probs(items: pd.DataFrame, t: int, method: str) -> dict[str, float]:
    hist = items[(items.year < t) & (items.slot == "text")].sort_values("year")
    counts = hist.theme.value_counts().reindex(THEMES, fill_value=0)
    if method == "uniform":
        p = np.ones(5)
    elif method == "frequency":
        p = counts.values + 1.0
    elif method == "no_repeat":
        # Frequency, but last year's text chapter gets the smoothed empirical repeat rate.
        p = counts.values + 1.0
        seq = hist.theme.tolist()
        if len(seq) > 1:
            repeats = sum(a == b for a, b in zip(seq, seq[1:]))
            rep_rate = (repeats + 0.5) / (len(seq) - 1 + 1.0)
            last = THEMES.index(seq[-1])
            p = p / p.sum()
            others = np.delete(np.arange(5), last)
            p[others] = p[others] / p[others].sum() * (1 - rep_rate)
            p[last] = rep_rate
    elif method == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        years = sorted(items.year.unique())
        train_years = [y for y in years if y < t and sum(1 for z in years if z < y) >= MIN_HISTORY]
        train = pd.concat([text_features(items, y) for y in train_years], ignore_index=True)
        m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=2000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(train[TEXT_FEATURES], train.y.astype(int))
        p = m.predict_proba(text_features(items, t)[TEXT_FEATURES])[:, 1]
    else:
        raise ValueError(method)
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    return {k: float(v) for k, v in zip(THEMES, p)}


def evaluate_text(items: pd.DataFrame) -> pd.DataFrame:
    truth = items[items.slot == "text"].set_index("year").theme
    rows = []
    for m in TEXT_METHODS:
        for t in [y for y in TEST_YEARS if y in truth.index]:
            p = text_probs(items, t, m)
            ranked = sorted(p, key=p.get, reverse=True)
            rows.append({"method": m, "year": t, "log_loss": -np.log(p[truth[t]]),
                         "top1": ranked[0] == truth[t], "top2": truth[t] in ranked[:2],
                         "brier": sum((p[th] - (th == truth[t])) ** 2 for th in THEMES)})
    return pd.DataFrame(rows).groupby("method")[["log_loss", "top1", "top2", "brier"]].mean().sort_values("log_loss")


def evaluate_essay(items: pd.DataFrame) -> pd.DataFrame:
    """Kept as a check: does history predict the 2 essay chapters better than a flat 40%?"""
    rows = []
    years = sorted(items.year.unique())
    for t in [y for y in TEST_YEARS if y in years]:
        hist = items[items.year < t]
        hy = sorted(hist.year.unique())
        w = recency_weights(t, hy)
        truth = set(items[(items.year == t) & items.slot.str.startswith("essay")].theme)
        for th in THEMES:
            x = np.array([int(((hist.year == y) & (hist.theme == th) & hist.slot.str.startswith("essay")).any())
                          for y in hy])
            p = float((w * x).sum() + 0.4) / (w.sum() + 1.0)
            yv = int(th in truth)
            rows.append({"recency_weighted": (p - yv) ** 2, "flat_40pct": (0.4 - yv) ** 2})
    return pd.DataFrame(rows).mean().to_frame("brier")


# --------------------------------------------------------------------------- facts
def chapter_facts(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_years = items.year.nunique()
    for th in THEMES:
        s = items[items.theme == th]
        txt = s[s.slot == "text"]
        rows.append({"theme": th, "appeared": s.year.nunique(), "of_years": n_years,
                     "as_text": len(txt), "last_text": int(txt.year.max()) if len(txt) else None,
                     "as_essay": int(s.slot.str.startswith("essay").sum()),
                     "as_short_ex": int(s.slot.str.startswith("ex").sum()),
                     "last_seen": int(s.year.max()) if len(s) else None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
@dataclass
class Results:
    items: pd.DataFrame
    chapters: pd.DataFrame
    papers: pd.DataFrame
    appear_eval: pd.DataFrame
    text_eval: pd.DataFrame
    essay_eval: pd.DataFrame
    forecast: pd.DataFrame
    text_method: str
    next_year: int


def run() -> Results:
    items, chapters, papers = load()
    appear_eval = evaluate_appear(items)
    text_eval = evaluate_text(items)
    essay_eval = evaluate_essay(items)
    text_method = text_eval.index[0]                      # lowest log loss in back-testing
    nxt = int(items.year.max()) + 1
    # Use whichever "appears" method had the lower back-test error.
    appear_method = appear_eval.brier.idxmin()
    if appear_method == "flat_rate":
        p_any = dict.fromkeys(THEMES, flat_appear_rate(items, nxt))
    else:
        p_any = appear_probs(items, nxt)
    p_text = text_probs(items, nxt, text_method)
    fc = chapters.copy()
    fc["p_appears"] = fc.theme.map(p_any)
    fc["p_text"] = fc.theme.map(p_text)
    for m in TEXT_METHODS:
        fc[f"p_text_{m}"] = fc.theme.map(text_probs(items, nxt, m))
    fc = fc.merge(chapter_facts(items), on="theme").sort_values("p_text", ascending=False).reset_index(drop=True)
    return Results(items, chapters, papers, appear_eval, text_eval, essay_eval, fc, text_method, nxt)


# --------------------------------------------------------------------------- figure
INK, INK2, GRID, BASE, BAR = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def _hbar(labels: list[str], values: list[float], title: str, subtitle: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(labels)
    h = 0.42 * n + 1.3
    fig, ax = plt.subplots(figsize=(8, h), dpi=150)
    y = np.arange(n)[::-1]
    ax.barh(y, values, height=0.62, color=BAR, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + 0.012, yi, f"{v:.0%}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.tick_params(axis="both", length=0)
    fig.text(0.01, 0.985, title, fontsize=12, color=INK, weight="bold", va="top")
    fig.text(0.01, 0.985 - 0.45 / h, subtitle, fontsize=9, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def make_figure(r: Results) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    c = r.forecast.sort_values("p_text", ascending=False)
    _hbar(c.chapter_en.tolist(), c.p_text.tolist(),
          f"BAC Informatique · Philosophy {r.next_year}: which chapter gets the 6-point text",
          f"Estimate from {r.items.year.nunique()} past papers; not a forecast of the actual exam",
          FIG / "text_chapter.png")
    return "figures/text_chapter.png"


# --------------------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{x:.0%}"


def write_report(r: Results, fig: str) -> str:
    items, fc, nxt = r.items, r.forecast, r.next_year
    first, last = int(items.year.min()), int(items.year.max())
    n = items.year.nunique()
    seq = items[items.slot == "text"].sort_values("year").merge(r.chapters[["theme", "chapter_ar"]], on="theme")
    repeats = sum(a == b for a, b in zip(seq.theme, seq.theme[1:]))
    te = r.text_eval
    best = te.loc[r.text_method]
    ml_better = te.loc["logistic", "log_loss"] < te.drop(index="logistic").log_loss.min()
    essay_ok = r.essay_eval.loc["recency_weighted", "brier"] < r.essay_eval.loc["flat_40pct", "brier"]
    ev = r.papers.evidence.value_counts()
    cross_medium = items[(items.confidence == "medium") & items.notes.fillna("").str.contains(
        r"SO\.|ID\.|PO\.|could be|uncertain", regex=True)]
    L = []
    w = L.append
    w(f"# BAC Informatique — Philosophy {nxt}: which chapters?\n")
    w(f"*BacScope {VERSION} · generated {date.today().isoformat()} by `python -m bacpred.models.philo` from "
      f"{n} papers sat by the Informatique section ({first}–{last}, main session). "
      "Statistical estimates from past papers, **not** a prediction of the actual exam.*\n")

    w("## 1. The short answer\n")
    top = fc.sort_values("p_text", ascending=False)
    lo, hi = fc.p_appears.min(), fc.p_appears.max()
    rng = _pct(lo) if round(lo, 2) == round(hi, 2) else f"{_pct(lo)}–{_pct(hi)}"
    w(f"* **All five chapters very probably appear** (about {rng} each): "
      "the paper covers almost the whole programme every year. Revise all five.\n"
      f"* **The 6-point text** is most likely on **{top.iloc[0].chapter_ar}** ({_pct(top.iloc[0].p_text)}) or "
      f"**{top.iloc[1].chapter_ar}** ({_pct(top.iloc[1].p_text)}); least likely on **{top.iloc[-1].chapter_ar}** "
      f"({_pct(top.iloc[-1].p_text)}), last year's text chapter.\n")

    w("## 2. The five chapters\n")
    w(f"| Chapter | Chance it appears | Chance it is the 6-pt text | Appeared ({first}–{last}) | Times as text | Last time as text | Times as essay subject |")
    w("|---|---|---|---|---|---|---|")
    for row in fc.itertuples():
        w(f"| {row.chapter_ar} — {row.chapter_fr} | {_pct(row.p_appears)} | **{_pct(row.p_text)}** "
          f"| {row.appeared}/{row.of_years} | {row.as_text} | {row.last_text} | {row.as_essay} |")
    w(f"\n![Which chapter gets the text]({fig})\n")
    w("**Text history:** " + " · ".join(f"{y} {c}" for y, c in zip(seq.year, seq.chapter_ar)) + "\n")
    w(f"The text chapter has repeated two years in a row **{repeats} times in {len(seq) - 1}**. "
      "That is a pattern in past papers, not a rule.\n")
    if not essay_ok:
        w("*No essay-subject % is given: in back-testing, history predicted the essay chapters worse than "
          "simply saying 40% (2 essay subjects out of 5 chapters).*\n")

    w("## 3. How much to trust these %\n")
    w(f"Each method was tested on the {TEST_YEARS[0]}–{TEST_YEARS[-1]} papers: for every year it only saw "
      "earlier papers, then its % were compared with what the exam really contained.\n")
    w("**Which chapter gets the text** (*error* = log loss and Brier, lower is better):\n")
    w("| Method | Right chapter 1st | Right chapter in top 2 | Error (log loss) | Error (Brier) |")
    w("|---|---|---|---|---|")
    for m, row in te.iterrows():
        mark = " ← used" if m == r.text_method else ""
        w(f"| {TEXT_METHODS[m]}{mark} | {_pct(row.top1)} | {_pct(row.top2)} | {row.log_loss:.2f} | {row.brier:.3f} |")
    w(f"\n**Reading it:** a pure guess gets the chapter first 20% of the time and in the top 2 40% of the time. "
      f"The method used gets {_pct(best.top1)} and {_pct(best.top2)}. "
      + ("Machine learning (logistic regression) scored best, " if ml_better else
         "Machine learning (logistic regression) did not beat the simple methods, ")
      + "but with only a handful of test years the differences are small — the one solid signal is that last "
      "year's text chapter rarely comes back.\n")
    ae = r.appear_eval
    flat_wins = ae.loc["flat_rate", "brier"] <= ae.loc["recency_weighted", "brier"]
    w(f"**Whether a chapter appears:** one flat % for every chapter had error {ae.loc['flat_rate', 'brier']:.3f}; "
      f"giving each chapter its own recency-weighted % had {ae.loc['recency_weighted', 'brier']:.3f} (lower is better). "
      + ("Per-chapter history did not help, so the same % is given to every chapter. " if flat_wins else
         "Per-chapter history helped, so each chapter gets its own %. ")
      + "Every chapter is near-certain, so there is little to predict here.\n")

    w("## 4. Data and limits\n")
    w(f"* **Exams used:** only papers sat by the **BAC Informatique** section, main session, {first}–{last} "
      f"(the 2008 paper is the new-regime one). Per-year evidence: `data/processed/philo_papers.csv`.\n"
      f"  * {ev.get('info_link', 0)} years: the Informatique file on bacweb.tn.")
    if not STRICT_INFO_LINKS:
        w(f"  * {ev.get('info_link_404', 0) + ev.get('info_link_wrong_year', 0)} years with a broken Informatique "
          "link on the site — 2016 and 2024 return 404, and the 2021 link serves the 2020 paper. The paper headers "
          "list **علوم الإعلامية** among the sections, so the identical Math-section copy was used. "
          "Set `STRICT_INFO_LINKS = True` to leave these years out.")
    w("* **Paper format (every year):** two short exercises (2 pts each), a text analysis (6 pts), "
      "an essay chosen from 2 subjects (10 pts). Informatique sits the same paper as the Math and "
      "Sciences sections (identical files).\n"
      f"* **Tagging:** {len(items)} items tagged by chapter by reading the scanned papers. "
      f"{len(cross_medium)} tags are uncertain between two chapters (`confidence = medium` in "
      "`data/processed/philo_items.csv`).\n"
      "* **Not included:** papers before 2008 (older programme) and the 2008 old-regime paper.\n"
      "* **What no model can know:** examiners' choices and programme changes. Every chapter can appear "
      "anywhere in the paper.\n")
    text = "\n".join(L)
    (OUT / f"philo_{nxt}.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    r = run()
    OUT.mkdir(exist_ok=True)
    cols = ["theme", "chapter_ar", "chapter_fr", "chapter_en", "p_appears", "p_text"] + \
           [f"p_text_{m}" for m in TEXT_METHODS] + ["appeared", "of_years", "as_text", "last_text", "as_essay"]
    r.forecast[cols].to_csv(OUT / f"philo_{r.next_year}_chapters.csv", index=False)
    r.text_eval.to_csv(OUT / "philo_eval_text.csv")
    (OUT / f"philo_{r.next_year}_text_chapter.json").write_text(json.dumps(
        {"section": SECTION, "method": r.text_method,
         "p_text": dict(zip(r.forecast.chapter_ar, r.forecast.p_text)),
         "p_appears": dict(zip(r.forecast.chapter_ar, r.forecast.p_appears))},
        ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(r, make_figure(r))
    pd.set_option("display.width", 200)
    print(f"Section: {SECTION}  papers: {r.items.year.nunique()} ({r.items.year.min()}-{r.items.year.max()})")
    print("\n== Text chapter: back-test ==\n" + r.text_eval.round(3).to_string())
    print("\n== Chapter appears: back-test ==\n" + r.appear_eval.round(3).to_string())
    print("\n== Essay chapter: back-test ==\n" + r.essay_eval.round(3).to_string())
    print(f"\n== {r.next_year} ==")
    print(r.forecast[["chapter_en", "p_appears", "p_text"]].round(2).to_string(index=False))
    print(f"\nReport: reports/philo_{r.next_year}.md")


if __name__ == "__main__":
    main()
