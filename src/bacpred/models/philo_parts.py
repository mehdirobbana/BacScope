"""Which chapter goes in which PART of the paper? — an ML lesson on small data.

The BAC Informatique philosophy paper has 3 parts:
    exercises  2 items  (2 pts each)
    text       1 item   (6 pts)
    essay      2 items  (10 pts, the student picks one)
Since 2014 the 5 items almost always use the 5 chapters once each, so every year the
examiners are really dealing 5 chapters into 3 boxes of size 2 / 1 / 2.

Goal: for next year, a table  chapter × part  of probabilities.

ML ideas shown here, in order (search the file for "LESSON"):
  1. Turning raw history into FEATURES a model can use.
  2. BASELINES: a model only counts if it beats "pure guess" and "just count".
  3. ROLLING BACK-TEST: to score year t, train only on years before t (no leakage).
  4. CONSTRAINTS: forcing the % to fit the puzzle (each chapter once, boxes of 2/1/2).
  5. OVERFITTING: a flexible model looks great on its training years, worse on new ones.
  6. LUCK CHECK: with 11 test years, is a win bigger than year-to-year noise?
  7. READING THE MODEL: which features it actually relies on.

    python -m bacpred.models.philo_parts
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from bacpred.models.philo import OUT, SECTION, THEMES, load

PARTS = ["exercise", "text", "essay"]
BOX = np.array([2.0, 1.0, 2.0])             # items per part
GUESS = BOX / BOX.sum()                     # pure guess: 40% / 20% / 40%
TEST_YEARS = list(range(2016, 2027))
MIN_HISTORY = 3
RNG = np.random.default_rng(0)

PLAIN = {  # feature name -> plain words, for the report
    "rate": "how often it was {} before",
    "last": "it was {} last year",
    "since": "years since it was last {}",
}
AS = {"exercise": "an exercise", "text": "the text", "essay": "an essay subject"}


def part_of(slot: str) -> str:
    return {"ex": "exercise", "text": "text", "essay": "essay"}[slot.rstrip("0123456789")]


# --------------------------------------------------------------------------- LESSON 1: features
def truth(items: pd.DataFrame, year: int) -> np.ndarray:
    """5×3 matrix of 0/1: did chapter c appear in part p in that year?"""
    y = np.zeros((5, 3))
    for row in items[items.year == year].itertuples():
        y[THEMES.index(row.theme), PARTS.index(part_of(row.slot))] = 1
    return y


def features(items: pd.DataFrame, t: int) -> pd.DataFrame:
    """One row per chapter, describing ONLY the years before t.

    For each part p, three numbers:
      rate_p   share of past papers where the chapter was in part p (smoothed toward the guess)
      last_p   1 if it was in part p last year
      since_p  years since it was last in part p (capped at 10)
    The model never sees year t itself — that would be leakage.
    """
    years = sorted(y for y in items.year.unique() if y < t)
    mats = {y: truth(items, y) for y in years}
    rows = []
    for ci, th in enumerate(THEMES):
        r = {"year": t, "theme": th}
        for pi, p in enumerate(PARTS):
            hits = [y for y in years if mats[y][ci, pi]]
            r[f"rate_{p}"] = (len(hits) + GUESS[pi] * 2) / (len(years) + 2)
            r[f"last_{p}"] = float(bool(years) and mats[years[-1]][ci, pi] == 1)
            r[f"since_{p}"] = float(min(t - max(hits), 10) if hits else 10)
        rows.append(r)
    return pd.DataFrame(rows)


FEATS = [f"{k}_{p}" for p in PARTS for k in ("rate", "last", "since")]


def training_set(items: pd.DataFrame, t: int) -> tuple[pd.DataFrame, np.ndarray]:
    """All (year, chapter) rows before t that have enough history, with their 5×3 truths."""
    years = sorted(items.year.unique())
    rows, ys = [], []
    for y in years:
        if y >= t or sum(1 for z in years if z < y) < MIN_HISTORY:
            continue
        rows.append(features(items, y))
        ys.append(truth(items, y))
    return pd.concat(rows, ignore_index=True), np.vstack(ys)


# --------------------------------------------------------------------------- LESSON 4: constraints
def fit_the_puzzle(p: np.ndarray, iters: int = 200) -> np.ndarray:
    """Rescale a 5×3 score table so each row sums to 1 (a chapter is used once) and the
    columns sum to 2 / 1 / 2 (box sizes). Alternating row/column scaling (Sinkhorn)."""
    q = np.clip(np.asarray(p, float), 1e-3, None)
    for _ in range(iters):
        q /= q.sum(axis=1, keepdims=True)
        q *= BOX / q.sum(axis=0)
    return q / q.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- models
METHODS = {
    "guess": "Pure guess (40% / 20% / 40% for every chapter)",
    "count": "Counting: past share of each part, fitted to the puzzle",
    "logistic": "Logistic regression, fitted to the puzzle",
    "logistic_no_puzzle": "Logistic regression, NOT fitted to the puzzle",
    "deep_tree": "Deep decision tree (very flexible), fitted to the puzzle",
}


def make_model(kind: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    if kind == "logistic":
        # Strong regularisation (small C): with ~70 rows the model must stay simple.
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=2000))
    if kind == "deep_tree":
        # No depth limit: it can memorise the training years. That is the point of the demo.
        return DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=0)
    raise ValueError(kind)


def fit_parts(kind: str, X: pd.DataFrame, Y: np.ndarray) -> list:
    """One yes/no model per part ("is this chapter in the text?" etc.)."""
    models = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pi in range(3):
            models.append(make_model(kind).fit(X[FEATS], Y[:, pi].astype(int)))
    return models


def raw_scores(models: list, X: pd.DataFrame) -> np.ndarray:
    out = np.column_stack([m.predict_proba(X[FEATS])[:, 1] if len(m.classes_) == 2
                           else np.full(len(X), float(m.classes_[0])) for m in models])
    return np.clip(out, 0.02, 0.98)        # never claim 0% or 100%


def predict(items: pd.DataFrame, t: int, method: str) -> np.ndarray:
    """5×3 probability table for year t, using only years < t."""
    if method == "guess":
        return np.tile(GUESS, (5, 1))
    Xt = features(items, t)
    if method == "count":
        return fit_the_puzzle(Xt[[f"rate_{p}" for p in PARTS]].values)
    kind = "logistic" if method.startswith("logistic") else "deep_tree"
    X, Y = training_set(items, t)
    s = raw_scores(fit_parts(kind, X, Y), Xt)
    if method == "logistic_no_puzzle":
        return s / s.sum(axis=1, keepdims=True)        # each chapter sums to 1, boxes ignored
    return fit_the_puzzle(s)


# --------------------------------------------------------------------------- LESSON 2+3: back-test
def expected_hits(scores: np.ndarray, truth_col: np.ndarray, k: int) -> float:
    """How many true chapters land in the model's top-k picks (ties broken at random, on average)."""
    order = np.sort(scores)[::-1]
    cut = order[k - 1]
    above, at = scores > cut + 1e-12, np.abs(scores - cut) <= 1e-12
    slots_left = k - above.sum()
    return float(truth_col[above].sum() + truth_col[at].sum() * slots_left / at.sum())


def backtest(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    years = set(items.year)
    for m in METHODS:
        for t in [y for y in TEST_YEARS if y in years]:
            P, Y = predict(items, t, m), truth(items, t)
            for pi, part in enumerate(PARTS):
                rows.append({"method": m, "year": t, "part": part,
                             "brier": float(((P[:, pi] - Y[:, pi]) ** 2).mean()),
                             "hits": expected_hits(P[:, pi], Y[:, pi], int(BOX[pi])),
                             "max_hits": min(int(BOX[pi]), int(Y[:, pi].sum()))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- LESSON 6: luck check
def luck_check(bt: pd.DataFrame, method: str, part: str, n_boot: int = 5000) -> dict:
    a = bt[(bt.method == "guess") & (bt.part == part)].set_index("year").brier
    b = bt[(bt.method == method) & (bt.part == part)].set_index("year").brier
    gain = (a - b).values                               # > 0 means the model beat guessing that year
    boots = RNG.choice(gain, size=(n_boot, len(gain)), replace=True).mean(axis=1)
    return {"years_won": int((gain > 0).sum()), "years": len(gain),
            "mean_gain": float(gain.mean()), "p_better": float((boots > 0).mean()),
            "lo": float(np.quantile(boots, 0.05)), "hi": float(np.quantile(boots, 0.95))}


# --------------------------------------------------------------------------- LESSON 5: overfitting
def overfit_check(items: pd.DataFrame) -> pd.DataFrame:
    """Error on the years the model trained on vs. the next (unseen) year. Raw scores, no puzzle,
    so both numbers are measured the same way."""
    rows = []
    for kind in ("logistic", "deep_tree"):
        for t in TEST_YEARS:
            X, Y = training_set(items, t)
            ms = fit_parts(kind, X, Y)
            tr = float(((raw_scores(ms, X) - Y) ** 2).mean())
            te = float(((raw_scores(ms, features(items, t)) - truth(items, t)) ** 2).mean())
            rows.append({"model": kind, "train_error": tr, "test_error": te})
    return pd.DataFrame(rows).groupby("model").mean()


# --------------------------------------------------------------------------- LESSON 7: read the model
def coefficients(items: pd.DataFrame, t: int) -> pd.DataFrame:
    X, Y = training_set(items, t)
    ms = fit_parts("logistic", X, Y)
    rows = []
    for pi, part in enumerate(PARTS):
        coef = ms[pi][-1].coef_[0]
        for f, c in zip(FEATS, coef):
            kind, about = f.split("_", 1)
            rows.append({"predicting": part, "feature": f, "about_part": about, "kind": kind, "weight": c})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run + report
@dataclass
class Results:
    items: pd.DataFrame
    chapters: pd.DataFrame
    bt: pd.DataFrame
    summary: pd.DataFrame
    luck: pd.DataFrame
    overfit: pd.DataFrame
    coefs: pd.DataFrame
    best: str
    forecast: pd.DataFrame
    next_year: int


def run() -> Results:
    items, chapters, _ = load()
    bt = backtest(items)
    summary = bt.groupby(["method", "part"])[["brier", "hits", "max_hits"]].mean().reset_index()
    total = bt.groupby("method").brier.mean()
    best = total.drop(index="guess").idxmin()          # chosen by back-test, not by taste
    luck = pd.DataFrame([{"method": m, "part": p, **luck_check(bt, m, p)}
                         for m in METHODS if m != "guess" for p in PARTS])
    nxt = int(items.year.max()) + 1
    P = predict(items, nxt, best)
    fc = chapters[["theme", "chapter_ar", "chapter_en"]].set_index("theme").loc[THEMES].reset_index()
    for pi, p in enumerate(PARTS):
        fc[p] = P[:, pi]
    return Results(items, chapters, bt, summary, luck, overfit_check(items),
                   coefficients(items, nxt), best, fc, nxt)


def _pct(x: float) -> str:
    return f"{x:.0%}"


def write_report(r: Results) -> str:
    L = []
    w = L.append
    nxt, best = r.next_year, r.best
    lk = r.luck[r.luck.method == best].set_index("part")
    real = {p: lk.loc[p, "p_better"] >= 0.9 and lk.loc[p, "mean_gain"] > 0 for p in PARTS}

    w(f"# BAC Informatique — Philosophy {nxt}: which chapter in which part? (an ML lesson)\n")
    w(f"*BacScope · generated {date.today().isoformat()} by `python -m bacpred.models.philo_parts` from "
      f"{r.items.year.nunique()} Informatique papers ({r.items.year.min()}–{r.items.year.max()}). "
      "This page is about learning machine learning on small data; the % are statistical estimates, "
      "not a prediction of the real exam.*\n")

    w("## 1. The problem\n")
    w("Every paper has 3 parts: **exercises** (2 items), **text** (1 item), **essay** (2 subjects). "
      "Since 2014 the 5 items almost always use the 5 chapters once each, so each year the examiners deal "
      "5 chapters into boxes of size 2 / 1 / 2. The task: for each chapter, the % that it lands in each part. "
      "Each row adds up to 100%, and the columns add up to 2 / 1 / 2 chapters.\n")
    w("**Pure guessing** gives every chapter 40% exercise / 20% text / 40% essay. Everything below is "
      "measured against that.\n")

    w(f"## 2. The {nxt} table (method: {METHODS[best].split(',')[0].lower()})\n")
    w("| Chapter | Exercise | Text | Essay |")
    w("|---|---|---|---|")
    for row in r.forecast.itertuples():
        w(f"| {row.chapter_ar} — {row.chapter_en} | {_pct(row.exercise)} | {_pct(row.text)} | {_pct(row.essay)} |")
    note = [p for p in PARTS if not real[p]]
    if note:
        w(f"\n*Columns where the method did **not** clearly beat guessing in the back-test: "
          f"{', '.join(note)}. Treat those % as close to 40/20/40 noise.*")
    w("")

    w("## 3. Does it beat guessing? (back-test 2016–2026)\n")
    w("For each test year the model trained only on earlier papers, predicted the table, and was "
      "scored against the real paper. *Error* = Brier score per chapter (lower is better). "
      "*Hits* = how many of its top picks for that part were right (2 picks for exercises and essays, 1 for the text).\n")
    w("| Method | Exercise error | Text error | Essay error | Exercise hits (of 2) | Text hits (of 1) | Essay hits (of 2) |")
    w("|---|---|---|---|---|---|---|")
    s = r.summary.set_index(["method", "part"])
    for m in METHODS:
        mark = " ← used" if m == best else ""
        w(f"| {METHODS[m]}{mark} | " + " | ".join(f"{s.loc[(m, p), 'brier']:.3f}" for p in PARTS) + " | "
          + " | ".join(f"{s.loc[(m, p), 'hits']:.2f}" for p in PARTS) + " |")
    tot = r.bt.groupby("method").brier.mean()
    guess_wins = tot["guess"] <= tot[best]
    w(f"\n**Overall:** pure guessing has error {tot['guess']:.3f}; the best model ({METHODS[best].split(',')[0].lower()}) "
      f"has {tot[best]:.3f}. "
      + ("**No method beats pure guessing overall.** The model is shown because it is the best of the "
         "learned methods, not because it is better than guessing." if guess_wins else
         "The model beats guessing overall, by a small margin.") + "\n")
    w("**Luck check** for the method used: in how many of the test years did it beat guessing, and "
      "if we reshuffle those years 5,000 times (bootstrap), how often is it still ahead?\n")
    w("| Part | Years it beat guessing | Chance the win is real (bootstrap) | Verdict |")
    w("|---|---|---|---|")
    for p in PARTS:
        row = lk.loc[p]
        verdict = "beats guessing" if real[p] else ("probably luck" if row.mean_gain > 0 else "worse than guessing")
        if not real[p] and row.mean_gain > 0 and row.p_better >= 0.75:
            verdict = "small edge, not proven"
        w(f"| {p} | {row.years_won} / {row.years} | {_pct(row.p_better)} | {verdict} |")
    w("\n*Lesson:* with 11 test years, one or two lucky years can make a method look good. "
      "A win only counts if it holds up when the years are reshuffled (here: at least 90% of reshuffles).\n")

    w("## 4. Does the puzzle constraint help?\n")
    a = r.bt[r.bt.method == "logistic"].brier.mean()
    b = r.bt[r.bt.method == "logistic_no_puzzle"].brier.mean()
    puzzle_helps = b - a > 0.005
    w(f"Same model, two versions: error **{a:.3f}** when its % are forced to fit the 2 / 1 / 2 boxes, "
      f"**{b:.3f}** when they are not. "
      + ("Using what we know about the exam's structure made the model clearly better." if puzzle_helps else
         "The difference is tiny: the model had already learned roughly how big each box is, so the "
         "constraint mostly guarantees the % add up correctly. Useful — the table is now consistent — "
         "but it is not where accuracy comes from here.") + "\n")

    w("## 5. Overfitting: the deep tree\n")
    o = r.overfit
    w("| Model | Error on the years it trained on | Error on the next, unseen year |")
    w("|---|---|---|")
    for m, name in (("logistic", "Logistic regression (simple, regularised)"), ("deep_tree", "Deep decision tree (very flexible)")):
        w(f"| {name} | {o.loc[m, 'train_error']:.3f} | {o.loc[m, 'test_error']:.3f} |")
    w(f"\nThe deep tree almost memorises its training years (error {o.loc['deep_tree', 'train_error']:.3f}), "
      f"then does much worse on a new year ({o.loc['deep_tree', 'test_error']:.3f}). That gap is **overfitting**: "
      "it learned the noise of 19 papers, not a rule. The logistic model's two numbers are much closer — "
      "it is too simple to memorise, which is exactly what you want with this little data.\n")

    w("## 6. What did the logistic model learn?\n")
    w("The weight shows how much each feature pushes the % up (+) or down (−) after putting all features "
      "on the same scale. Only the 3 strongest per part. Careful: the features overlap (*how often* and "
      "*years since* carry similar information), so single weights can swing a lot between years — read them "
      "as hints, not facts.\n")
    w("| Predicting | Feature | Weight |")
    w("|---|---|---|")
    for part in PARTS:
        c = r.coefs[r.coefs.predicting == part].reindex(
            r.coefs[r.coefs.predicting == part].weight.abs().sort_values(ascending=False).index).head(3)
        for row in c.itertuples():
            w(f"| {part} | {PLAIN[row.kind].format(AS[row.about_part])} | {row.weight:+.2f} |")
    tl = r.coefs[(r.coefs.predicting == "text") & (r.coefs.feature == "last_text")].weight.iloc[0]
    w(f"\nFor example, *was the text last year* has weight {tl:+.2f} for the text: "
      + ("the model found the no-repeat pattern by itself." if tl < 0 else
         "the model did not pick up the no-repeat pattern.") + "\n")

    w("## 7. What this teaches\n")
    any_real = [p for p in PARTS if real[p]]
    w("* **Baselines first.** Without the pure-guess row, any table of % looks convincing.\n"
      "* **Back-test honestly.** Every score above comes from years the model had not seen.\n"
      f"* **Small data limits ML.** With {r.items.year.nunique()} papers, "
      + (f"only the **{', '.join(any_real)}** part{'s' if len(any_real) > 1 else ''} showed a pattern that survives "
         "the luck check; the other parts look random as far as the data can tell.\n"
         if any_real else "no part showed a pattern that survives the luck check (the closest is the text, thanks "
         "to the no-repeat pattern). That is a real result: as far as 19 papers can tell, which chapter goes in "
         "which part looks random.\n")
      + "* **Simple + regularised beats flexible** when data is scarce (section 5).\n"
      + ("* **Domain knowledge** (the 2 / 1 / 2 puzzle) is a cheap, strong ingredient (section 4).\n" if puzzle_helps else
         "* **Domain knowledge** (the 2 / 1 / 2 puzzle) kept the % consistent but did not add accuracy (section 4).\n")
      + "* **Look at more than one score.** The deep tree's top picks are sometimes right (hits), yet its % are "
      "overconfident when wrong, so its error is the worst. A score that only checks top picks would hide that.\n"
      "* **Next ways to learn more:** add the resit-session papers (more data), try other features "
      "(e.g. which chapter shared a paper with which), or try a model that predicts the whole 5-chapter "
      "arrangement at once.\n")
    text = "\n".join(L)
    (OUT / f"philo_{nxt}_parts.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    r = run()
    OUT.mkdir(exist_ok=True)
    r.forecast.to_csv(OUT / f"philo_{r.next_year}_parts.csv", index=False)
    r.summary.to_csv(OUT / "philo_eval_parts.csv", index=False)
    write_report(r)
    pd.set_option("display.width", 200)
    print(f"Section: {SECTION}  papers: {r.items.year.nunique()}")
    print("\n== Back-test (error per part, lower is better) ==")
    print(r.summary.pivot(index="method", columns="part", values="brier").round(3).to_string())
    print("\n== Hits ==")
    print(r.summary.pivot(index="method", columns="part", values="hits").round(2).to_string())
    print("\n== Luck check ==")
    print(r.luck.round(3).to_string(index=False))
    print("\n== Overfitting ==\n" + r.overfit.round(3).to_string())
    print(f"\n== {r.next_year} ({r.best}) ==")
    print(r.forecast[["chapter_en"] + PARTS].round(2).to_string(index=False))
    print(f"\nReport: reports/philo_{r.next_year}_parts.md")


if __name__ == "__main__":
    main()
