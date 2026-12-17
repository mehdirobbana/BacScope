"""Philosophy (scientific sections) — concept and text-theme probability models.

Data: data/processed/philo_items.csv — 5 items per paper (ex1, ex2, text, essay1, essay2),
2008 (new regime) to 2026, tagged with a 5-theme / 15-concept taxonomy.

Two prediction tasks:
  A. concept presence: for year t and concept c, P(c appears in any of the 5 slots).
  B. text theme: which of the 5 themes gets the 6-point text analysis.

Evaluation is rolling-origin (expanding window): to score year t, every model
is fitted / its statistics computed on years < t only. No exam ever predicts itself.

    python -m bacpred.models.philo            # evaluation + 2027 estimates -> reports/
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bacpred.config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "reports"
FIRST_YEAR = 2008
MIN_HISTORY = 3            # a training row needs >= 3 earlier years
TEST_YEARS = list(range(2016, 2027))
THEMES = ["SO", "ID", "SC", "ET", "PO"]
K = 5                      # 5 slots per paper
HALF_LIFE = 4.0            # years, for the recency-weighted baseline

FEATURES = ["rate_all", "rate_3", "rate_5", "last_year", "years_since", "streak",
            "theme_share", "text_rate", "ew_rate"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = pd.read_csv(DATA / "philo_items.csv")
    tax = pd.read_csv(DATA / "philo_taxonomy.csv")
    unknown = set(items.concept) - set(tax.concept)
    if unknown:
        raise ValueError(f"concepts missing from taxonomy: {unknown}")
    bad = items.groupby("year").slot.count()
    if (bad != 5).any():
        raise ValueError(f"years without exactly 5 items: {bad[bad != 5].to_dict()}")
    return items, tax


def presence_matrix(items: pd.DataFrame, concepts: list[str]) -> pd.DataFrame:
    years = sorted(items.year.unique())
    m = pd.DataFrame(0, index=years, columns=concepts)
    for y, c in items[["year", "concept"]].itertuples(index=False):
        m.loc[y, c] = 1
    return m


# --------------------------------------------------------------------------- features
def features_for_year(t: int, pres: pd.DataFrame, items: pd.DataFrame, tax: pd.DataFrame) -> pd.DataFrame:
    """Features for predicting year t, using only years < t."""
    hist = pres.loc[pres.index < t]
    hi = items[items.year < t]
    n = len(hist)
    rows = []
    theme_of = dict(zip(tax.concept, tax.theme))
    theme_counts = hi.theme.value_counts()
    concept_counts = hi.concept.value_counts()
    text_counts = hi[hi.slot == "text"].concept.value_counts()
    w = 0.5 ** ((t - 1 - hist.index.values) / HALF_LIFE)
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
            "rate_all": (col.sum() + 1) / (n + 2),                       # Laplace-smoothed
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


# --------------------------------------------------------------------------- models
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


MODELS = ["frequency", "recency_weighted", "logistic", "lightgbm"]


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


def evaluate_concepts(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for t in TEST_YEARS:
        train, test = panel[panel.year < t], panel[panel.year == t]
        y = test.y.values.astype(int)
        base = np.full(len(y), train.y.mean())                 # climatology reference for Brier
        rows.append({"year": t, "model": "base_rate", **ranking_metrics(y, base + 1e-9 * np.arange(len(y)))})
        for name in MODELS:
            rows.append({"year": t, "model": name, **ranking_metrics(y, fit_predict(name, train, test))})
    per_year = pd.DataFrame(rows)
    summary = per_year.groupby("model")[["precision@5", "recall@5", "avg_precision", "brier"]].mean()
    summary["ap_std_across_years"] = per_year.groupby("model").avg_precision.std()
    return per_year, summary.sort_values("avg_precision", ascending=False)


# --------------------------------------------------------------------------- task B
def text_theme_probs(items: pd.DataFrame, t: int, method: str) -> dict[str, float]:
    hist = items[(items.year < t) & (items.slot == "text")].sort_values("year")
    counts = hist.theme.value_counts().reindex(THEMES, fill_value=0)
    if method == "uniform":
        p = np.ones(5)
    elif method == "frequency":
        p = counts.values + 1.0
    elif method == "no_repeat":
        # Frequency, but last year's text theme gets the smoothed empirical repeat rate.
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


# --------------------------------------------------------------------------- main
@dataclass
class Results:
    concept_summary: pd.DataFrame
    concept_per_year: pd.DataFrame
    text_summary: pd.DataFrame
    forecast: pd.DataFrame
    text_forecast: dict


def run() -> Results:
    items, tax = load()
    concepts = tax.concept.tolist()
    pres = presence_matrix(items, concepts)
    panel = build_panel(pres, items, tax)
    per_year, summary = evaluate_concepts(panel)
    text_summary = evaluate_text(items)

    # 2027: fit on everything available, features from 2008-2026.
    f27 = features_for_year(2027, pres, items, tax)
    best = summary.drop(index="base_rate").index[0]
    f27["p_frequency"] = fit_predict("frequency", panel, f27)
    f27["p_logistic"] = fit_predict("logistic", panel, f27)
    f27["p_lightgbm"] = fit_predict("lightgbm", panel, f27)
    f27["p_recency_weighted"] = fit_predict("recency_weighted", panel, f27)
    f27["best_model"] = best
    f27["p_best"] = f27[f"p_{best}"]
    last = items.groupby("concept").year.max()
    f27["last_seen"] = f27.concept.map(last)
    f27["times_seen"] = f27.concept.map(pres.sum())
    f27 = f27.merge(tax[["concept", "name_fr", "name_ar"]], on="concept")
    forecast = f27.sort_values("p_best", ascending=False)
    text_fc = text_theme_probs(items, 2027, text_summary.index[0])
    return Results(summary, per_year, text_summary, forecast, {"method": text_summary.index[0], "p": text_fc})


def main() -> None:
    r = run()
    OUT.mkdir(exist_ok=True)
    r.concept_per_year.to_csv(OUT / "philo_eval_per_year.csv", index=False)
    r.forecast.to_csv(OUT / "philo_2027_concepts.csv", index=False)
    (OUT / "philo_2027_text_theme.json").write_text(json.dumps(r.text_forecast, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("== Task A: concept presence (rolling origin, test 2016-2026) ==")
    print(r.concept_summary.round(3))
    print("\n== Task B: theme of the 6-point text ==")
    print(r.text_summary.round(3))
    print("\n== 2027 concept estimates ==")
    print(r.forecast[["concept", "name_fr", "p_best", "p_frequency", "p_logistic", "p_lightgbm",
                      "times_seen", "last_seen"]].round(2).to_string(index=False))
    print("\n== 2027 text theme ==", {k: round(v, 2) for k, v in r.text_forecast["p"].items()},
          "method:", r.text_forecast["method"])


if __name__ == "__main__":
    main()
