# BAC Philosophy 2027 — scientific sections (Math · Sciences exp. · Info)

*BacScope v0.2 · generated 2026-12-17 by `python -m bacpred.models.philo` from 19 papers (2008–2026, main session). These are statistical estimates from past papers, **not** a prediction of the actual exam.*

> **v0.2 status:** chapters are the **5 official programme chapters**. The ideas inside each chapter are still **provisional** (built from the papers themselves) until a good resource for each chapter's sub-points is found. Small dataset: 19 papers.

## 1. The short answer

* **All five chapters will very probably appear** — the paper covers nearly the whole programme every year (chance of each chapter appearing: 83%–93%). Revise all five.
* **The 6-point text** is most likely on **الخصوصية والكونية (31%)** or **الدولة (31%)**.
* **Ideas most likely to come up:** النمذجة العلمية (93%), السعادة (78%), الغير والاعتراف (65%), المواطنة (53%).

## 2. Chapters

| Chapter | Chance it appears | Chance it is the 6-pt text | Appeared (2008–2026) | Times as text | Last time as text |
|---|---|---|---|---|---|
| الخصوصية والكونية — La spécificité et l'universalité | 87% | **31%** | 18/19 | 5 | 2024 |
| الدولة — L'État | 93% | **31%** | 19/19 | 5 | 2023 |
| الإنية والغيرية — L'ipséité et l'altérité | 92% | **20%** | 18/19 | 3 | 2025 |
| الخير والسعادة — Le bien et le bonheur | 83% | **15%** | 14/19 | 2 | 2022 |
| النمذجة — La modélisation | 93% | **3%** | 19/19 | 4 | 2026 |

*No essay-subject % is shown: in the back-test, guessing it from past papers did worse than simply saying 40% (2 essay subjects out of 5 chapters) for every chapter. Past essays do not help predict the next ones.*

![Which chapter gets the text](figures/text_chapter.png)

**Text history:** 2008 Particularity & Universality · 2009 Modelling · 2010 The Good & Happiness · 2011 Particularity & Universality · 2012 Modelling · 2013 Self & Otherness · 2014 The State · 2015 Modelling · 2016 The State · 2017 Particularity & Universality · 2018 The State · 2019 Particularity & Universality · 2020 Self & Otherness · 2021 The State · 2022 The Good & Happiness · 2023 The State · 2024 Particularity & Universality · 2025 Self & Otherness · 2026 Modelling

The text chapter has repeated two years in a row **0 times in 18** — that is why last year's text chapter gets a low %. It is a pattern in past papers, not a rule.

## 3. Ideas inside each chapter (provisional)

![Chance each idea appears](figures/ideas.png)

| Chapter | Idea | Chance it appears | Came up (of 19) | Last seen |
|---|---|---|---|---|
| الخصوصية والكونية | الهوية والكونية — Identité et universalité | **40%** | 8 | 2025 |
| الخصوصية والكونية | الاختلاف والتنوع الثقافي — Diversité culturelle et tolérance | **35%** | 9 | 2023 |
| الخصوصية والكونية | العولمة — Mondialisation | **24%** | 2 | 2026 |
| الدولة | المواطنة — La citoyenneté | **53%** | 10 | 2026 |
| الدولة | الدولة والقانون — L'État et la loi | **41%** | 6 | 2025 |
| الدولة | الديمقراطية — La démocratie | **12%** | 2 | 2021 |
| الدولة | الحرية والنظام — Liberté et ordre | **9%** | 2 | 2017 |
| الدولة | الحق والقوة — Le droit et la force | **8%** | 2 | 2015 |
| الإنية والغيرية | الغير والاعتراف — Autrui et la reconnaissance | **65%** | 14 | 2025 |
| الإنية والغيرية | الجسد — Le corps | **21%** | 2 | 2026 |
| الإنية والغيرية | الذات وتشكلها — La constitution du soi | **20%** | 4 | 2024 |
| الخير والسعادة | السعادة — Le bonheur | **78%** | 10 | 2026 |
| الخير والسعادة | الواجب والأخلاق — Le devoir et la morale | **12%** | 4 | 2016 |
| النمذجة | النمذجة العلمية — La modélisation scientifique | **93%** | 17 | 2026 |
| النمذجة | العلم والحقيقة — Science / vérité et critique de la science | **7%** | 2 | 2012 |

Inside a chapter the ideas compete: the chapter almost surely appears, and the % says which idea it is likely to be about. A low % does **not** rule an idea out — it has only been rare so far.

## 4. How much to trust these %

Each method was tested on 2016–2026: for every year, it only saw earlier papers, then its guesses were compared with what the exam really contained.

**Ideas — which method guesses best?** (*top-5 hits* = how many of its 5 highest-% ideas really appeared, out of 5; *score* = average precision, higher is better; *error* = Brier score, lower is better)

| Method | Top-5 hits | Score | ± year to year | Error |
|---|---|---|---|---|
| Recency-weighted frequency (recent years count more) | 3.1 / 5 | 0.77 | 0.10 | 0.154 |
| Logistic regression | 3.3 / 5 | 0.76 | 0.12 | 0.158 |
| Frequency (how often it came up) | 3.2 / 5 | 0.76 | 0.10 | 0.163 |
| LightGBM (gradient-boosted trees) | 3.2 / 5 | 0.72 | 0.17 | 0.169 |
| No information (same % for every idea) | 1.1 / 5 | 0.33 | 0.06 | 0.220 |

**Result:** every method beats guessing by a wide margin, but the machine-learning models do not beat simple counting — the differences are smaller than the year-to-year swings. With 19 papers that is expected. The % shown above use **recency-weighted frequency (recent years count more)**, the best-scoring method.

**Are the % honest?** When the method gave an idea a certain %, how often did it really appear?

| Method said | Times | It said on average | It really appeared |
|---|---|---|---|
| 0-20% | 65 | 12% | 9% |
| 20-40% | 38 | 29% | 26% |
| 40-60% | 33 | 48% | 45% |
| 60-80% | 15 | 70% | 67% |
| 80-100% | 14 | 87% | 93% |

If the last two columns are close, a 70% really behaves like 70%. Rows with few predictions are noisy.

**Text chapter:** the method used guessed the right chapter first 18% of the time and in its top 2 45% of the time (pure guessing: 20% and 40%). So it cannot really pick the text chapter; the one useful signal is that last year's text chapter is unlikely to return. **Essay chapters:** error 0.280 vs 0.240 for a flat 40% guess (lower is better) — no better than guessing, so not shown.

## 5. Data and limits

* **Source:** bacweb.tn (catalog API + archive pages), collected with `python -m bacpred.cli collect`; papers downloaded and checked by SHA-256. Math, Sciences exp. and Info take one common paper (identical files).
* **Paper format (every year):** two short exercises (2 pts each), a text analysis (6 pts), an essay chosen from 2 subjects (10 pts).
* **Tagging:** 95 items tagged by reading the scanned papers (no text layer in the PDFs). 7 tags are uncertain (`confidence = medium` in `data/processed/philo_items.csv`).
* **Site errors handled:** the 2021 Sciences link serves the 2020 paper (the real 2021 paper is the Math file); two Info links (2016, 2024) return 404, so the identical Math/Sciences copies were used.
* **Not included:** the 2008 old-regime paper and 1994–2007 papers (older programme).
* **What no model can know:** examiners' choices and programme changes. Every chapter can appear.
