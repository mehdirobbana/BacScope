# BAC Philosophy — Scientific sections (Math · Sciences exp. · Info): 2027 topic estimates

*Generated from 19 papers (main session, 2008 new regime → 2026). Statistical estimates, not a prediction of the actual exam.*

> **First try (v0.1):** small dataset and a freestyle taxonomy built from the papers, not from the official programme. A cleaner version based on chapter-by-chapter course resources is planned.

## 1. Facts (directly observed in the papers)

| Observation | Evidence |
|---|---|
| Math, Sciences exp., Info (plus Technique & Economics) sit **one common philosophy paper** | byte-identical PDFs on bacweb.tn for Math/Sciences/Info; paper headers also list Economics & Technique |
| Every paper has the same structure: Ex.1 (2 pts), Ex.2 (2 pts), text analysis (6 pts), essay — 1 of 2 subjects (10 pts) | all 19 papers |
| Papers almost always cover **all five themes**: Self & Other, Identity/Universality, Science/Modelling, Ethics, Politics | 12 of the 13 papers 2014–2026 (exception: 2021 had no Ethics and no Identity item, two Politics and two Self & Other); 13 of 19 overall — Ethics is the theme most often missing (2008, 2009, 2011, 2013, 2021) |
| Scientific **modelling (النمذجة)** appeared in **17 of 19** years | missing only 2009, 2012 (science framed as truth/critique) |
| The theme of the 6-point text **has never been the same two years in a row** | 0 repeats in 18 transitions |
| Only main-session papers are published for these sections | no "contrôle" philosophy paper on the site |

So "which *theme* will appear in 2027" has a nearly uninformative answer: very likely all five. The questions with real uncertainty are **which concept inside each theme** and **which theme gets the text**.

## 2. Estimates for 2027

### 2a. Probability that each concept appears somewhere in the paper

Model shown: recency-weighted frequency (best average precision in back-testing; see §3). Other models given for comparison — their disagreement is a fair picture of the uncertainty.

| Concept | Theme | **P(2027)** | freq. baseline | logistic | LightGBM | seen (of 19) | last seen |
|---|---|---|---|---|---|---|---|
| Scientific modelling — النمذجة العلمية | Science | **0.93** | 0.86 | 0.94 | 0.82 | 17 | 2026 |
| Happiness — السعادة | Ethics | **0.78** | 0.52 | 0.84 | 0.86 | 10 | 2026 |
| The Other & recognition — الغير والاعتراف | Self & Other | **0.65** | 0.71 | 0.61 | 0.47 | 14 | 2025 |
| Citizenship — المواطنة | Politics | **0.53** | 0.52 | 0.34 | 0.46 | 10 | 2026 |
| State & law — الدولة والقانون | Politics | **0.41** | 0.33 | 0.38 | 0.30 | 6 | 2025 |
| Identity & universality — الهوية والكونية | Identity | **0.40** | 0.43 | 0.25 | 0.44 | 8 | 2025 |
| Cultural diversity & tolerance — الاختلاف والتنوع الثقافي | Identity | **0.35** | 0.48 | 0.46 | 0.49 | 9 | 2023 |
| Globalization — العولمة | Identity | 0.24 | 0.14 | 0.16 | 0.20 | 2 | 2026 |
| The body — الجسد | Self & Other | 0.21 | 0.14 | 0.18 | 0.14 | 2 | 2026 |
| Constitution of the self — الذات وتشكلها | Self & Other | 0.20 | 0.24 | 0.18 | 0.15 | 4 | 2024 |
| Democracy — الديمقراطية | Politics | 0.12 | 0.14 | 0.12 | 0.09 | 2 | 2021 |
| Duty & morality — الواجب والأخلاق | Ethics | 0.12 | 0.24 | 0.17 | 0.10 | 4 | 2016 |
| Freedom & order — الحرية والنظام | Politics | 0.09 | 0.14 | 0.13 | 0.10 | 2 | 2017 |
| Right & force — الحق والقوة | Politics | 0.08 | 0.14 | 0.14 | 0.10 | 2 | 2015 |
| Science & truth / critique — العلم والحقيقة | Science | 0.07 | 0.14 | 0.11 | 0.15 | 2 | 2012 |

**How to read it.** Inside a theme the probabilities compete: Politics will almost surely appear, and it is most likely to be about *citizenship* or *state & law*. Ethics in recent years means *happiness* (all 9 ethics items since 2017); *duty* has not appeared since 2016. The low-probability concepts are **not** ruled out — the models only say they have been rare.

### 2b. Which theme gets the 6-point text?

| Theme | P(text theme in 2027) |
|---|---|
| Identity / Universality | 0.31 |
| Politics | 0.31 |
| Self & Other | 0.20 |
| Ethics | 0.15 |
| Science / Modelling | 0.03 |

Science is low only because it was the 2026 text and the text theme has never repeated in consecutive years (an empirical pattern over 18 transitions, not a rule). Beyond that, this model is barely better than guessing (top-1 accuracy 18%, same as uniform).

**Text history:** 2008 ID · 2009 SC · 2010 ET · 2011 ID · 2012 SC · 2013 SO · 2014 PO · 2015 SC · 2016 PO · 2017 ID · 2018 PO · 2019 ID · 2020 SO · 2021 PO · 2022 ET · 2023 PO · 2024 ID · 2025 SO · 2026 SC

## 3. How the models were evaluated

* **Unit:** (year, concept) — 15 concepts × 16 years with ≥ 3 years of history.
* **Rolling origin:** to score year *t*, all statistics and model fits use only years < *t*. Test years 2016–2026 (11 papers). No paper is ever used to predict itself.
* **Features** (all computed from earlier years only): smoothed overall rate, rate over last 3 / 5 years, appeared last year, years since last appearance, current streak, share within its theme, how often it was the text, exponentially-weighted rate (half-life 4 years).

| Model | Precision@5 | Recall@5 | Avg. precision | ± (std across years) | Brier |
|---|---|---|---|---|---|
| Recency-weighted frequency | 0.62 | 0.63 | **0.78** | 0.10 | **0.154** |
| Logistic regression | **0.66** | **0.67** | 0.76 | 0.12 | 0.158 |
| Frequency (Laplace) | 0.64 | 0.65 | 0.76 | 0.10 | 0.163 |
| LightGBM (depth 2) | 0.64 | 0.65 | 0.72 | 0.17 | 0.169 |
| Base rate (no information) | 0.22 | 0.23 | 0.33 | 0.06 | 0.220 |

**Conclusion.** All models are far better than chance (≈ 3 of the 5 slots of a future paper are in the model's top-5 concepts), but **the machine-learning models do not beat simple frequency counting** — the differences (≤ 0.06 AP) are smaller than the year-to-year spread. With 19 papers this is the expected and honest outcome; LightGBM is the least stable. XGBoost was not added: with ~240 training rows it would add nothing a depth-2 LightGBM does not show. Sentence embeddings were not needed because items were tagged by hand into a fixed taxonomy.

## 4. Data and its limits

* **Source:** bacweb.tn catalog (`get_subjects.php`) and legacy pages, collected by `python -m bacpred.cli collect`; papers downloaded and checked by SHA-256. Item table: `data/processed/philo_items.csv` (original Arabic prompt for exercises and essays; for texts, author/work and a short description rather than the excerpt).
* **Tagging:** 95 items tagged by reading the scanned papers (the PDFs have no text layer). 88 high confidence, **7 medium** (could reasonably belong to another theme) — listed in the CSV `notes` column and awaiting human review. Changing a tag and re-running `python -m bacpred.models.philo` regenerates every number here.
* **Site errors found and handled:** the file at `bac/2021/principale/sciences_ex/philo.pdf` is the **2020** paper (header reads 2020; byte-identical to the 2020 files) — the real 2021 paper is the math-section file. `bac/2016/…/informatique/philo.pdf` and `bac/2024/…/informatique/philo.pdf` return 404 (the shared math/sciences copies were used).
* **Out of scope:** the 2008 old-regime (AR) paper and 1994–2007 papers (pre-reform curriculum). The taxonomy is derived from the papers themselves, not from the official programme document.
* **What this cannot know:** examiners' choices, curriculum changes, deliberate avoidance of recent topics beyond what 19 papers show. A concept with low probability can still appear.
