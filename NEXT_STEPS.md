# Next steps — BacScope v0.2

Goal: for each subject, give the **% chance that each chapter/topic appears in the next BAC**, with a plain-language explanation of how reliable those % are.

## Where v0.1 stands (2026-12-17)

* Subject: Philosophy, scientific sections (Math, Sciences exp., Info share one paper).
* Data: 19 papers (2008–2026), 95 items, freestyle 5-theme / 15-concept taxonomy → `data/processed/`.
* Models: frequency, recency-weighted, logistic regression, LightGBM; back-tested 2016–2026.
* Result: all models far better than chance; ML does **not** beat simple frequency counting.

## v0.2 plan

1. **Collect chapter resources** (in progress): official programme / course material for each chapter.
2. **Rebuild the taxonomy** from those resources instead of from the papers (`data/processed/philo_taxonomy.csv`).
3. **Re-tag the 95 items** against the new taxonomy (`data/processed/philo_items.csv`).
4. **Review the 7 uncertain tags** (marked `medium` in the `confidence` column):
   | Year · slot | Current tag | Alternative |
   |---|---|---|
   | 2009 · ex1 | SO.other | ID.diversity |
   | 2009 · ex2 | PO.citizenship | ID.universal |
   | 2010 · essay1 | ID.diversity | SO.other |
   | 2011 · ex1 | SO.self | ID.universal |
   | 2013 · ex1 | SO.self | PO.state_law or ET.duty |
   | 2014 · essay1 | ET.duty | ET.happiness |
   | 2025 · ex1 | ET.happiness | ET.duty |
5. **Rerun the models**: `python -m bacpred.models.philo`.
6. **Make the report generate itself**: `reports/philo_2027.md` is hand-written in v0.1.
7. **Make the % easier to trust**: add a bar chart of % per topic, plus a calibration check ("when the model said ~70%, how often did it happen?").
8. Commit and push as **v0.2**.

## Later ideas

* More text-based subjects, easiest first: Philosophy (Lettres section), English, History-Geography. Same pipeline, a few hours each.
* A one-page web view of the results for the portfolio.
* Math/Physics only after an OCR + formula pipeline exists (hard: scanned PDFs, formulas).

## Setup tips (Windows)

* Put the virtual environment at a **short path**, e.g. `py -m venv C:\venvs\bac`; long paths broke a library DLL.
* Install from the cloned repo folder: `C:\venvs\bac\Scripts\python.exe -m pip install -e . scikit-learn lightgbm pandas`.
* Raw PDFs and the database are not in git. Rebuild them with `python -m bacpred.cli collect`, then `python -m bacpred.cli download --section math,sciences_ex,informatique --subject philo --kind statement`.
* bacweb.tn facts: TLS certificate expired (the code uses http); search results include placeholder rows marked `vide`; most PDFs are scans with no text layer.

To resume with Claude: open the cloned repo and say "continue BacScope v0.2 from NEXT_STEPS.md".
