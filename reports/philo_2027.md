# BAC Informatique — Philosophy 2027: which chapters?

*BacScope v0.3 · generated 2026-12-18 by `python -m bacpred.models.philo` from 19 papers sat by the Informatique section (2008–2026, main session). Statistical estimates from past papers, **not** a prediction of the actual exam.*

## 1. The short answer

* **All five chapters very probably appear** (about 93% each): the paper covers almost the whole programme every year. Revise all five.
* **The 6-point text** is most likely on **الإنية والغيرية** (27%) or **الدولة** (25%); least likely on **النمذجة** (7%), last year's text chapter.

## 2. The five chapters

| Chapter | Chance it appears | Chance it is the 6-pt text | Appeared (2008–2026) | Times as text | Last time as text | Times as essay subject |
|---|---|---|---|---|---|---|
| الإنية والغيرية — L'ipséité et l'altérité | 93% | **27%** | 18/19 | 3 | 2025 | 7 |
| الدولة — L'État | 93% | **25%** | 19/19 | 5 | 2023 | 9 |
| الخصوصية والكونية — La spécificité et l'universalité | 93% | **21%** | 18/19 | 5 | 2024 | 9 |
| الخير والسعادة — Le bien et le bonheur | 93% | **19%** | 14/19 | 2 | 2022 | 6 |
| النمذجة — La modélisation | 93% | **7%** | 19/19 | 4 | 2026 | 7 |

![Which chapter gets the text](figures/text_chapter.png)

**Text history:** 2008 الخصوصية والكونية · 2009 النمذجة · 2010 الخير والسعادة · 2011 الخصوصية والكونية · 2012 النمذجة · 2013 الإنية والغيرية · 2014 الدولة · 2015 النمذجة · 2016 الدولة · 2017 الخصوصية والكونية · 2018 الدولة · 2019 الخصوصية والكونية · 2020 الإنية والغيرية · 2021 الدولة · 2022 الخير والسعادة · 2023 الدولة · 2024 الخصوصية والكونية · 2025 الإنية والغيرية · 2026 النمذجة

The text chapter has repeated two years in a row **0 times in 18**. That is a pattern in past papers, not a rule.

*No essay-subject % is given: in back-testing, history predicted the essay chapters worse than simply saying 40% (2 essay subjects out of 5 chapters).*

## 3. How much to trust these %

Each method was tested on the 2016–2026 papers: for every year it only saw earlier papers, then its % were compared with what the exam really contained.

**Which chapter gets the text** (*error* = log loss and Brier, lower is better):

| Method | Right chapter 1st | Right chapter in top 2 | Error (log loss) | Error (Brier) |
|---|---|---|---|---|
| Logistic regression (machine learning) ← used | 36% | 64% | 1.43 | 0.742 |
| Frequency + last year's text chapter rarely returns | 18% | 45% | 1.48 | 0.779 |
| Pure guess (20% each) | 18% | 45% | 1.61 | 0.800 |
| Frequency (how often each chapter was the text) | 9% | 36% | 1.72 | 0.842 |

**Reading it:** a pure guess gets the chapter first 20% of the time and in the top 2 40% of the time. The method used gets 36% and 64%. Machine learning (logistic regression) scored best, but with only a handful of test years the differences are small — the one solid signal is that last year's text chapter rarely comes back.

**Whether a chapter appears:** one flat % for every chapter had error 0.040; giving each chapter its own recency-weighted % had 0.051 (lower is better). Per-chapter history did not help, so the same % is given to every chapter. Every chapter is near-certain, so there is little to predict here.

## 4. Data and limits

* **Exams used:** only papers sat by the **BAC Informatique** section, main session, 2008–2026 (the 2008 paper is the new-regime one). Per-year evidence: `data/processed/philo_papers.csv`.
  * 16 years: the Informatique file on bacweb.tn.
  * 3 years with a broken Informatique link on the site — 2016 and 2024 return 404, and the 2021 link serves the 2020 paper. The paper headers list **علوم الإعلامية** among the sections, so the identical Math-section copy was used. Set `STRICT_INFO_LINKS = True` to leave these years out.
* **Paper format (every year):** two short exercises (2 pts each), a text analysis (6 pts), an essay chosen from 2 subjects (10 pts). Informatique sits the same paper as the Math and Sciences sections (identical files).
* **Tagging:** 95 items tagged by chapter by reading the scanned papers. 5 tags are uncertain between two chapters (`confidence = medium` in `data/processed/philo_items.csv`).
* **Not included:** papers before 2008 (older programme) and the 2008 old-regime paper.
* **What no model can know:** examiners' choices and programme changes. Every chapter can appear anywhere in the paper.
