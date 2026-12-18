# BAC Informatique — Philosophy 2027: which chapter in which part? (an ML lesson)

*BacScope · generated 2026-12-18 by `python -m bacpred.models.philo_parts` from 19 Informatique papers (2008–2026). This page is about learning machine learning on small data; the % are statistical estimates, not a prediction of the real exam.*

## 1. The problem

Every paper has 3 parts: **exercises** (2 items), **text** (1 item), **essay** (2 subjects). Since 2014 the 5 items almost always use the 5 chapters once each, so each year the examiners deal 5 chapters into boxes of size 2 / 1 / 2. The task: for each chapter, the % that it lands in each part. Each row adds up to 100%, and the columns add up to 2 / 1 / 2 chapters.

**Pure guessing** gives every chapter 40% exercise / 20% text / 40% essay. Everything below is measured against that.

## 2. The 2027 table (method: logistic regression)

| Chapter | Exercise | Text | Essay |
|---|---|---|---|
| الإنية والغيرية — Self & Otherness | 33% | 26% | 42% |
| الخصوصية والكونية — Particularity & Universality | 52% | 20% | 28% |
| النمذجة — Modelling | 48% | 3% | 49% |
| الخير والسعادة — The Good & Happiness | 47% | 11% | 42% |
| الدولة — The State | 20% | 40% | 40% |

*Columns where the method did **not** clearly beat guessing in the back-test: exercise, text, essay. Treat those % as close to 40/20/40 noise.*

## 3. Does it beat guessing? (back-test 2016–2026)

For each test year the model trained only on earlier papers, predicted the table, and was scored against the real paper. *Error* = Brier score per chapter (lower is better). *Hits* = how many of its top picks for that part were right (2 picks for exercises and essays, 1 for the text).

| Method | Exercise error | Text error | Essay error | Exercise hits (of 2) | Text hits (of 1) | Essay hits (of 2) |
|---|---|---|---|---|---|---|
| Pure guess (40% / 20% / 40% for every chapter) | 0.240 | 0.160 | 0.240 | 0.80 | 0.20 | 0.80 |
| Counting: past share of each part, fitted to the puzzle | 0.246 | 0.174 | 0.268 | 0.91 | 0.00 | 0.45 |
| Logistic regression, fitted to the puzzle ← used | 0.246 | 0.152 | 0.256 | 0.82 | 0.45 | 0.73 |
| Logistic regression, NOT fitted to the puzzle | 0.247 | 0.152 | 0.258 | 0.73 | 0.45 | 0.73 |
| Deep decision tree (very flexible), fitted to the puzzle | 0.321 | 0.181 | 0.290 | 0.91 | 0.27 | 0.98 |

**Overall:** pure guessing has error 0.213; the best model (logistic regression) has 0.218. **No method beats pure guessing overall.** The model is shown because it is the best of the learned methods, not because it is better than guessing.

**Luck check** for the method used: in how many of the test years did it beat guessing, and if we reshuffle those years 5,000 times (bootstrap), how often is it still ahead?

| Part | Years it beat guessing | Chance the win is real (bootstrap) | Verdict |
|---|---|---|---|
| exercise | 6 / 11 | 37% | worse than guessing |
| text | 7 / 11 | 86% | small edge, not proven |
| essay | 5 / 11 | 17% | worse than guessing |

*Lesson:* with 11 test years, one or two lucky years can make a method look good. A win only counts if it holds up when the years are reshuffled (here: at least 90% of reshuffles).

## 4. Does the puzzle constraint help?

Same model, two versions: error **0.218** when its % are forced to fit the 2 / 1 / 2 boxes, **0.219** when they are not. The difference is tiny: the model had already learned roughly how big each box is, so the constraint mostly guarantees the % add up correctly. Useful — the table is now consistent — but it is not where accuracy comes from here.

## 5. Overfitting: the deep tree

| Model | Error on the years it trained on | Error on the next, unseen year |
|---|---|---|
| Logistic regression (simple, regularised) | 0.177 | 0.220 |
| Deep decision tree (very flexible) | 0.000 | 0.408 |

The deep tree almost memorises its training years (error 0.000), then does much worse on a new year (0.408). That gap is **overfitting**: it learned the noise of 19 papers, not a rule. The logistic model's two numbers are much closer — it is too simple to memorise, which is exactly what you want with this little data.

## 6. What did the logistic model learn?

The weight shows how much each feature pushes the % up (+) or down (−) after putting all features on the same scale. Only the 3 strongest per part. Careful: the features overlap (*how often* and *years since* carry similar information), so single weights can swing a lot between years — read them as hints, not facts.

| Predicting | Feature | Weight |
|---|---|---|
| exercise | years since it was last the text | -0.53 |
| exercise | how often it was the text before | -0.35 |
| exercise | it was an exercise last year | -0.26 |
| text | it was the text last year | -0.64 |
| text | how often it was an essay subject before | +0.56 |
| text | it was an exercise last year | +0.35 |
| essay | years since it was last the text | +0.46 |
| essay | years since it was last an exercise | -0.45 |
| essay | how often it was an exercise before | +0.25 |

For example, *was the text last year* has weight -0.64 for the text: the model found the no-repeat pattern by itself.

## 7. What this teaches

* **Baselines first.** Without the pure-guess row, any table of % looks convincing.
* **Back-test honestly.** Every score above comes from years the model had not seen.
* **Small data limits ML.** With 19 papers, no part showed a pattern that survives the luck check (the closest is the text, thanks to the no-repeat pattern). That is a real result: as far as 19 papers can tell, which chapter goes in which part looks random.
* **Simple + regularised beats flexible** when data is scarce (section 5).
* **Domain knowledge** (the 2 / 1 / 2 puzzle) kept the % consistent but did not add accuracy (section 4).
* **Look at more than one score.** The deep tree's top picks are sometimes right (hits), yet its % are overconfident when wrong, so its error is the worst. A score that only checks top picks would hide that.
* **Next ways to learn more:** add the resit-session papers (more data), try other features (e.g. which chapter shared a paper with which), or try a model that predicts the whole 5-chapter arrangement at once.
