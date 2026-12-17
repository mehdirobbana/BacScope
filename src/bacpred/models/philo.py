"""Philosophy (scientific sections) — chapter and idea probability models (BacScope v0.2).

Data (data/processed/):
  philo_items.csv     5 items per paper (ex1, ex2, text, essay1, essay2), 2008 (new regime) - 2026
  philo_chapters.csv  the 5 official programme chapters
  philo_taxonomy.csv  15 provisional ideas ("concepts") inside those chapters

Questions answered for the next exam:
  1. P(chapter appears anywhere)            - near-certain for every chapter, shown for completeness
  2. P(chapter is the 6-point text)         - which chapter gets the text analysis
  3. P(chapter is one of the 2 essay subjects)
  4. P(idea appears anywhere)               - the most informative level

Every probability is back-tested rolling-origin: to score year t, only years < t are used.
No exam ever predicts itself.

    python -m bacpred.models.philo        # evaluation + forecasts + reports/philo_2027.md + figures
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
FIRST_YEAR = 2008
MIN_HISTORY = 3            # a training row needs >= 3 earlier years
TEST_YEARS = list(range(2016, 2027))
THEMES = ["SO", "ID", "SC", "ET", "PO"]
K = 5                      # 5 slots per paper
HALF_LIFE = 4.0            # years, for recency weighting
VERSION = "v0.2"

FEATURES = ["rate_all", "rate_3", "rate_5", "last_year", "years_since", "streak",
            "theme_share", "text_rate", "ew_rate"]


# --------------------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    items = pd.read_csv(DATA / "philo_items.csv")
    tax = pd.read_csv(DATA / "philo_taxonomy.csv")
    chapters = pd.read_csv(DATA / "philo_chapters.csv")
    if set(tax.theme) - set(chapters.theme):
        raise ValueError("taxonomy has themes that are not official chapters")
    unknown = set(items.concept) - set(tax.concept)
    if unknown:
        raise ValueError(f"concepts missing from taxonomy: {unknown}")
    n = items.groupby("year").slot.count()
    if (n != 5).any():
        raise ValueError(f"years without exactly 5 items: {n[n != 5].to_dict()}")
    return items, tax, chapters


def presence_matrix(items: pd.DataFrame, labels: list[str], col: str) -> pd.DataFrame:
    years = sorted(items.year.unique())
    m = pd.DataFrame(0, index=years, columns=labels)
    for y, c in items[["year", col]].itertuples(index=False):
        m.loc[y, c] = 1
    return m


def recency_weights(t: int, years) -> np.ndarray:
    return 0.5 ** ((t - 1 - np.asarray(years)) / HALF_LIFE)


# --------------------------------------------------------------------------- ideas (concepts)
def features_for_year(t: int, pres: pd.DataFrame, items: pd.DataFrame, tax: pd.DataFrame) -> pd.DataFrame:
    """Features for predicting year t, using only years < t."""
    hist = pres.loc[pres.index < t]
    hi = items[items.year < t]
    n = len(hist)
    theme_of = dict(zip(tax.concept, tax.theme))
    theme_counts = hi.theme.value_counts()
    concept_counts = hi.concept.value_counts()
    text_counts = hi[hi.slot == "text"].concept.value_counts()
    w = recency_weights(t, hist.index.values)
    rows = []
    for c in pres.columns:
        col = hist[c].values
        seen = np.flatnonzero(col)
        streak = 0
        for v in col[::-1]:
            if not v:
                break
            streak += 1
        rows.append({
            "year": t, "concept": c, "theme": theme_of[c], "n_hist": n,
            "rate_all": (col.sum() + 1) / (n + 2),
            "rate_3": col[-3:].mean() if n else 0.0,
            "rate_5": col[-5:].mean() if n else 0.0,
            "last_year": int(col[-1]) if n else 0,
            "years_since": (n - seen[-1]) if len(seen) else n + 1,
            "streak": streak,
            "theme_share": (concept_counts.get(c, 0) + 0.5) / (theme_counts.get(theme_of[c], 0) + 1.0),
            "text_rate": text_counts.get(c, 0) / max(n, 1),
            "ew_rate": float((w * col).sum() / w.sum()) if n else 0.0,
        })
    out = pd.DataFrame(rows)
    out["y"] = pres.loc[t].values if t in pres.index else np.nan
    return out


def build_panel(pres, items, tax) -> pd.DataFrame:
    years = [y for y in pres.index if y - FIRST_YEAR >= MIN_HISTORY]
    return pd.concat([features_for_year(y, pres, items, tax) for y in years], ignore_index=True)


MODELS = ["frequency", "recency_weighted", "logistic", "lightgbm"]
MODEL_LABELS = {"frequency": "Frequency (how often it came up)",
                "recency_weighted": "Recency-weighted frequency (recent years count more)",
                "logistic": "Logistic regression", "lightgbm": "LightGBM (gradient-boosted trees)",
                "base_rate": "No information (same % for every idea)"}


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    if name == "frequency":
        return test.rate_all.values
    if name == "recency_weighted":
        return test.ew_rate.values * 0.9 + 0.05
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=2000))
        m.fit(train[FEATURES], train.y.astype(int))
        return m.predict_proba(test[FEATURES])[:, 1]
    if name == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, num_leaves=4, max_depth=2,
                               min_child_samples=8, reg_lambda=2.0, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=0, verbose=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(train[FEATURES], train.y.astype(int))
            return m.predict_proba(test[FEATURES])[:, 1]
    raise ValueError(name)


def ranking_metrics(y: np.ndarray, p: np.ndarray, k: int = K) -> dict:
    order = np.argsort(-p, kind="stable")
    top = y[order[:k]]
    rel = y.sum()
    hits, ap = 0, 0.0
    for i, v in enumerate(y[order], 1):
        if v:
            hits += 1
            ap += hits / i
    return {"precision@5": top.sum() / k, "recall@5": top.sum() / rel if rel else np.nan,
            "avg_precision": ap / rel if rel else np.nan, "brier": float(np.mean((p - y) ** 2))}


def evaluate_concepts(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for t in TEST_YEARS:
        train, test = panel[panel.year < t], panel[panel.year == t]
        y = test.y.values.astype(int)
        base = np.full(len(y), train.y.mean())
        rows.append({"year": t, "model": "base_rate", **ranking_metrics(y, base + 1e-9 * np.arange(len(y)))})
        for name in MODELS:
            p = fit_predict(name, train, test)
            rows.append({"year": t, "model": name, **ranking_metrics(y, p)})
            preds.append(pd.DataFrame({"year": t, "model": name, "concept": test.concept.values, "p": p, "y": y}))
    per_year = pd.DataFrame(rows)
    summary = per_year.groupby("model")[["precision@5", "recall@5", "avg_precision", "brier"]].mean()
    summary["ap_std"] = per_year.groupby("model").avg_precision.std()
    return per_year, summary.sort_values("avg_precision", ascending=False), pd.concat(preds, ignore_index=True)


def calibration(preds: pd.DataFrame, model: str) -> pd.DataFrame:
    """Reliability table: when the model said ~X%, how often did the idea actually appear?"""
    p = preds[preds.model == model]
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    g = p.assign(bin=pd.cut(p.p, bins, labels=labels, right=False)).groupby("bin", observed=False)
    return pd.DataFrame({"predictions": g.size(), "avg_predicted": g.p.mean(), "actually_appeared": g.y.mean()})


# --------------------------------------------------------------------------- chapters
def chapter_appear_prob(items: pd.DataFrame, t: int, slots: list[str] | None, prior: float) -> dict[str, float]:
    """Recency-weighted rate of a chapter appearing (in any slot, or in the given slots),
    shrunk toward `prior` with one pseudo-year."""
    hist = items[items.year < t]
    years = sorted(hist.year.unique())
    w = recency_weights(t, years)
    sel = hist if slots is None else hist[hist.slot.isin(slots)]
    out = {}
    for th in THEMES:
        x = np.array([int(((sel.year == y) & (sel.theme == th)).any()) for y in years])
        out[th] = float((w * x).sum() + prior) / (w.sum() + 1.0)
    return out


def text_theme_probs(items: pd.DataFrame, t: int, method: str) -> dict[str, float]:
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
        if seq:
            repeats = sum(a == b for a, b in zip(seq, seq[1:]))
            rep_rate = (repeats + 0.5) / (len(seq) - 1 + 1.0) if len(seq) > 1 else 0.2
            last = THEMES.index(seq[-1])
            p = p / p.sum()
            others = np.delete(np.arange(5), last)
            p[others] = p[others] / p[others].sum() * (1 - rep_rate)
            p[last] = rep_rate
    else:
        raise ValueError(method)
    p = p / p.sum()
    return {k: float(v) for k, v in zip(THEMES, p)}


def evaluate_text(items: pd.DataFrame) -> pd.DataFrame:
    truth = items[items.slot == "text"].set_index("year").theme
    rows = []
    for m in ["uniform", "frequency", "no_repeat"]:
        for t in TEST_YEARS:
            p = text_theme_probs(items, t, m)
            ranked = sorted(p, key=p.get, reverse=True)
            rows.append({"model": m, "year": t, "log_loss": -np.log(p[truth[t]]),
                         "top1": ranked[0] == truth[t], "top2": truth[t] in ranked[:2]})
    return pd.DataFrame(rows).groupby("model")[["log_loss", "top1", "top2"]].mean().sort_values("log_loss")


def evaluate_essay(items: pd.DataFrame) -> pd.DataFrame:
    """Brier score of P(chapter is an essay subject) vs. the flat 2-in-5 guess."""
    rows = []
    for t in TEST_YEARS:
        truth = set(items[(items.year == t) & items.slot.str.startswith("essay")].theme)
        p = chapter_appear_prob(items, t, ["essay1", "essay2"], prior=0.4)
        for th in THEMES:
            y = int(th in truth)
            rows.append({"year": t, "recency_weighted": (p[th] - y) ** 2, "flat_40pct": (0.4 - y) ** 2})
    return pd.DataFrame(rows)[["recency_weighted", "flat_40pct"]].mean().to_frame("brier")


# --------------------------------------------------------------------------- facts
def chapter_facts(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_years = items.year.nunique()
    recent = items[items.year >= 2014]
    for th in THEMES:
        s = items[items.theme == th]
        txt = s[s.slot == "text"]
        rows.append({"theme": th, "appeared": s.year.nunique(), "of_years": n_years,
                     "appeared_since_2014": recent[recent.theme == th].year.nunique(),
                     "years_since_2014": recent.year.nunique(),
                     "as_text": len(txt), "last_text": int(txt.year.max()) if len(txt) else None,
                     "as_essay": int(s.slot.str.startswith("essay").sum()),
                     "as_short_ex": int(s.slot.str.startswith("ex").sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
@dataclass
class Results:
    items: pd.DataFrame
    tax: pd.DataFrame
    chapters: pd.DataFrame
    concept_summary: pd.DataFrame
    concept_per_year: pd.DataFrame
    calib: pd.DataFrame
    text_summary: pd.DataFrame
    essay_summary: pd.DataFrame
    forecast: pd.DataFrame
    chapter_forecast: pd.DataFrame
    best: str


def run() -> Results:
    items, tax, chapters = load()
    pres = presence_matrix(items, tax.concept.tolist(), "concept")
    panel = build_panel(pres, items, tax)
    per_year, summary, preds = evaluate_concepts(panel)
    best = summary.drop(index="base_rate").index[0]
    calib = calibration(preds, best)
    text_summary = evaluate_text(items)
    essay_summary = evaluate_essay(items)

    nxt = int(items.year.max()) + 1
    f = features_for_year(nxt, pres, items, tax)
    for m in MODELS:
        f[f"p_{m}"] = fit_predict(m, panel, f)
    f["p_best"] = f[f"p_{best}"]
    f["last_seen"] = f.concept.map(items.groupby("concept").year.max())
    f["times_seen"] = f.concept.map(pres.sum())
    f = f.merge(tax[["concept", "name_fr", "name_ar"]], on="concept").merge(
        chapters[["theme", "chapter_ar", "chapter_en"]], on="theme")
    forecast = f.sort_values("p_best", ascending=False).reset_index(drop=True)

    p_any = chapter_appear_prob(items, nxt, None, prior=0.5)
    p_text = text_theme_probs(items, nxt, text_summary.index[0])
    p_essay = chapter_appear_prob(items, nxt, ["essay1", "essay2"], prior=0.4)
    cf = chapters.copy()
    cf["p_appears"] = cf.theme.map(p_any)
    cf["p_text"] = cf.theme.map(p_text)
    cf["p_essay"] = cf.theme.map(p_essay)
    cf = cf.merge(chapter_facts(items), on="theme").sort_values("p_text", ascending=False)
    return Results(items, tax, chapters, summary, per_year, calib, text_summary, essay_summary,
                   forecast, cf.reset_index(drop=True), best)


# --------------------------------------------------------------------------- figures
INK, INK2, GRID, BASE, BAR = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def _hbar(labels: list[str], values: list[float], title: str, subtitle: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(labels)
    fig, ax = plt.subplots(figsize=(8, 0.42 * n + 1.3), dpi=150)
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
    fig.text(0.01, 0.985 - 0.45 / (0.42 * n + 1.3), subtitle, fontsize=9, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / (0.42 * n + 1.3)))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def make_figures(r: Results) -> dict[str, str]:
    FIG.mkdir(parents=True, exist_ok=True)
    nxt = int(r.items.year.max()) + 1
    f = r.forecast
    _hbar([f"{a}  ·  {b}" for a, b in zip(f.chapter_en, f.name_fr)], f.p_best.tolist(),
          f"Philosophy {nxt}: chance each idea appears",
          f"Estimate from {r.items.year.nunique()} past papers ({MODEL_LABELS[r.best].split(' (')[0].lower()}); not a forecast of the actual exam",
          FIG / "ideas.png")
    c = r.chapter_forecast.sort_values("p_text", ascending=False)
    _hbar(c.chapter_en.tolist(), c.p_text.tolist(),
          f"Philosophy {nxt}: which chapter gets the 6-point text",
          "Based on how often each chapter was the text, and that it has never repeated two years running",
          FIG / "text_chapter.png")
    return {"ideas": "figures/ideas.png", "text": "figures/text_chapter.png"}


# --------------------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{x:.0%}"


def write_report(r: Results, figs: dict[str, str]) -> str:
    nxt = int(r.items.year.max()) + 1
    first, last = int(r.items.year.min()), int(r.items.year.max())
    cf = r.chapter_forecast
    s = r.concept_summary
    text_seq = (r.items[r.items.slot == "text"].sort_values("year")
                .merge(r.chapters[["theme", "chapter_en"]], on="theme"))
    repeats = sum(a == b for a, b in zip(text_seq.theme, text_seq.theme[1:]))
    medium = r.items[r.items.confidence == "medium"]
    best_label = MODEL_LABELS[r.best]
    ml_gap = s.loc[["logistic", "lightgbm"], "avg_precision"].max() - s.loc[["frequency", "recency_weighted"], "avg_precision"].max()
    L = []
    w = L.append
    w(f"# BAC Philosophy {nxt} — scientific sections (Math · Sciences exp. · Info)\n")
    w(f"*BacScope {VERSION} · generated {date.today().isoformat()} by `python -m bacpred.models.philo` from "
      f"{r.items.year.nunique()} papers ({first}–{last}, main session). "
      "These are statistical estimates from past papers, **not** a prediction of the actual exam.*\n")
    w(f"> **{VERSION} status:** chapters are the **5 official programme chapters**. The ideas inside each chapter "
      "are still **provisional** (built from the papers themselves) until a good resource for each chapter's "
      "sub-points is found. Small dataset: 19 papers.\n")

    w("## 1. The short answer\n")
    top_text = cf.sort_values("p_text", ascending=False).iloc[:2]
    w(f"* **All five chapters will very probably appear** — the paper covers nearly the whole programme every year "
      f"(chance of each chapter appearing: {_pct(cf.p_appears.min())}–{_pct(cf.p_appears.max())}). Revise all five.\n"
      f"* **The 6-point text** is most likely on **{top_text.iloc[0].chapter_ar} ({_pct(top_text.iloc[0].p_text)})** "
      f"or **{top_text.iloc[1].chapter_ar} ({_pct(top_text.iloc[1].p_text)})**.\n"
      f"* **Ideas most likely to come up:** " +
      ", ".join(f"{row.name_ar} ({_pct(row.p_best)})" for row in r.forecast.head(4).itertuples()) + ".\n")

    # The essay-chapter % is only shown if it beat the flat 2-in-5 guess in the back-test.
    essay_ok = r.essay_summary.loc["recency_weighted", "brier"] < r.essay_summary.loc["flat_40pct", "brier"]
    w("## 2. Chapters\n")
    head = "| Chapter | Chance it appears | Chance it is the 6-pt text |"
    head += " Chance it is an essay subject |" if essay_ok else ""
    w(head + f" Appeared ({first}–{last}) | Times as text | Last time as text |")
    w("|---|---|---|" + ("---|" if essay_ok else "") + "---|---|---|")
    for row in cf.itertuples():
        essay = f" {_pct(row.p_essay)} |" if essay_ok else ""
        w(f"| {row.chapter_ar} — {row.chapter_fr} | {_pct(row.p_appears)} | **{_pct(row.p_text)}** |{essay}"
          f" {row.appeared}/{row.of_years} | {row.as_text} | {row.last_text} |")
    if not essay_ok:
        w("\n*No essay-subject % is shown: in the back-test, guessing it from past papers did worse than simply "
          "saying 40% (2 essay subjects out of 5 chapters) for every chapter. Past essays do not help predict the next ones.*")
    w(f"\n![Which chapter gets the text]({figs['text']})\n")
    w(f"**Text history:** " + " · ".join(f"{y} {c}" for y, c in zip(text_seq.year, text_seq.chapter_en)) + "\n")
    w(f"The text chapter has repeated two years in a row **{repeats} times in {len(text_seq) - 1}** — "
      "that is why last year's text chapter gets a low %. It is a pattern in past papers, not a rule.\n")

    w("## 3. Ideas inside each chapter (provisional)\n")
    w(f"![Chance each idea appears]({figs['ideas']})\n")
    w("| Chapter | Idea | Chance it appears | Came up (of 19) | Last seen |")
    w("|---|---|---|---|---|")
    for ch in cf.theme:
        sub = r.forecast[r.forecast.theme == ch].sort_values("p_best", ascending=False)
        for row in sub.itertuples():
            w(f"| {row.chapter_ar} | {row.name_ar} — {row.name_fr} | **{_pct(row.p_best)}** | {row.times_seen} | {row.last_seen} |")
    w("\nInside a chapter the ideas compete: the chapter almost surely appears, and the % says which idea "
      "it is likely to be about. A low % does **not** rule an idea out — it has only been rare so far.\n")

    w("## 4. How much to trust these %\n")
    w(f"Each method was tested on {TEST_YEARS[0]}–{TEST_YEARS[-1]}: for every year, it only saw earlier papers, "
      "then its guesses were compared with what the exam really contained.\n")
    w("**Ideas — which method guesses best?** (*top-5 hits* = how many of its 5 highest-% ideas really appeared, "
      "out of 5; *score* = average precision, higher is better; *error* = Brier score, lower is better)\n")
    w("| Method | Top-5 hits | Score | ± year to year | Error |")
    w("|---|---|---|---|---|")
    for m, row in s.iterrows():
        w(f"| {MODEL_LABELS[m]} | {row['precision@5'] * 5:.1f} / 5 | {row['avg_precision']:.2f} | {row['ap_std']:.2f} | {row['brier']:.3f} |")
    w(f"\n**Result:** every method beats guessing by a wide margin, but the machine-learning models "
      f"{'do not beat' if ml_gap <= 0.02 else 'only slightly beat'} simple counting — the differences are smaller "
      "than the year-to-year swings. With 19 papers that is expected. The % shown above use "
      f"**{best_label.lower()}**, the best-scoring method.\n")
    w("**Are the % honest?** When the method gave an idea a certain %, how often did it really appear?\n")
    w("| Method said | Times | It said on average | It really appeared |")
    w("|---|---|---|---|")
    for b, row in r.calib.iterrows():
        if row.predictions:
            w(f"| {b} | {int(row.predictions)} | {_pct(row.avg_predicted)} | {_pct(row.actually_appeared)} |")
    w("\nIf the last two columns are close, a 70% really behaves like 70%. Rows with few predictions are noisy.\n")
    t = r.text_summary
    w(f"**Text chapter:** the method used guessed the right chapter first {_pct(t.iloc[0].top1)} of the time and "
      f"in its top 2 {_pct(t.iloc[0].top2)} of the time (pure guessing: 20% and 40%). So it cannot really pick "
      "the text chapter; the one useful signal is that last year's text chapter is unlikely to return. "
      f"**Essay chapters:** error {r.essay_summary.loc['recency_weighted', 'brier']:.3f} vs "
      f"{r.essay_summary.loc['flat_40pct', 'brier']:.3f} for a flat 40% guess (lower is better)"
      f"{'.' if essay_ok else ' — no better than guessing, so not shown.'}\n")

    w("## 5. Data and limits\n")
    w("* **Source:** bacweb.tn (catalog API + archive pages), collected with `python -m bacpred.cli collect`; "
      "papers downloaded and checked by SHA-256. Math, Sciences exp. and Info take one common paper (identical files).\n"
      "* **Paper format (every year):** two short exercises (2 pts each), a text analysis (6 pts), "
      "an essay chosen from 2 subjects (10 pts).\n"
      f"* **Tagging:** {len(r.items)} items tagged by reading the scanned papers (no text layer in the PDFs). "
      f"{len(medium)} tags are uncertain (`confidence = medium` in `data/processed/philo_items.csv`).\n"
      "* **Site errors handled:** the 2021 Sciences link serves the 2020 paper (the real 2021 paper is the Math file); "
      "two Info links (2016, 2024) return 404, so the identical Math/Sciences copies were used.\n"
      "* **Not included:** the 2008 old-regime paper and 1994–2007 papers (older programme).\n"
      "* **What no model can know:** examiners' choices and programme changes. Every chapter can appear.\n")
    text = "\n".join(L)
    (OUT / f"philo_{nxt}.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    r = run()
    OUT.mkdir(exist_ok=True)
    nxt = int(r.items.year.max()) + 1
    r.concept_per_year.to_csv(OUT / "philo_eval_per_year.csv", index=False)
    r.forecast.to_csv(OUT / f"philo_{nxt}_concepts.csv", index=False)
    r.chapter_forecast.to_csv(OUT / f"philo_{nxt}_chapters.csv", index=False)
    r.calib.to_csv(OUT / "philo_calibration.csv")
    (OUT / f"philo_{nxt}_text_theme.json").write_text(json.dumps(
        {"method": r.text_summary.index[0], "p": dict(zip(r.chapter_forecast.chapter_en, r.chapter_forecast.p_text))},
        indent=2), encoding="utf-8")
    figs = make_figures(r)
    write_report(r, figs)
    pd.set_option("display.width", 200)
    print(f"== Ideas: back-test {TEST_YEARS[0]}-{TEST_YEARS[-1]} ==")
    print(r.concept_summary.round(3).to_string())
    print("\n== Reliability of the % (", r.best, ") ==")
    print(r.calib.round(2).to_string())
    print("\n== Text chapter ==\n" + r.text_summary.round(3).to_string())
    print("\n== Essay chapter ==\n" + r.essay_summary.round(3).to_string())
    print(f"\n== {nxt} chapters ==")
    print(r.chapter_forecast[["chapter_en", "p_appears", "p_text", "p_essay"]].round(2).to_string(index=False))
    print(f"\nReport: reports/philo_{nxt}.md  Figures: reports/figures/")


if __name__ == "__main__":
    main()
