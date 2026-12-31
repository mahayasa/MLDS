---
name: mlds
description: Rank synthetic data generators and build a balanced training set with MLDS (Python package synthselector). Use when the user has a real tabular classification dataset plus one or more synthetic versions of it (SMOTE, CTGAN, TVAE, Gaussian copula, TabDDPM, ForestDiffusion, etc.) and wants to know which generator is best, compare synthetic data quality or utility, pick the top-k generators, or oversample/rebalance a minority class with synthetic rows (Balanced Union Sampling). Also use for "which synthetic data should I use", "evaluate my synthetic datasets", "TSTR / train on real+synthetic", or "density score of synthetic data".
---

# MLDS: ensemble synthetic data selection

MLDS answers one question: **given several synthetic datasets for the same classification task, which ones actually help a classifier, and how do I combine the best of them into a balanced training set?**

Pipeline (details in `references/method.md`):

1. **Train and measure.** For each generator, train a panel of classifiers (SVM, KNN, DT, RF, plus LightGBM/XGBoost when installed) on real train + that synthetic set, and score them on a held-out real test set with macro F1, ROC-AUC and G-Mean.
2. **Score.** Composite = 0.4·F1 + 0.3·AUC + 0.3·G-Mean (weights configurable).
3. **Aggregate.** Rank generators within each classifier, then by mean rank across classifiers. Top-k = lowest mean rank.
4. **Balance (optional).** Balanced Union Sampling draws an equal quota of synthetic minority rows from each top-k generator until the minority class matches the majority.
5. **Density score (optional, model-free).** How much of the synthetic data falls inside the real-data manifold.

## Inputs you need

| Input | Requirement |
|---|---|
| Real **train** CSV | Has the label column |
| Real **test** CSV | Held out, never used to make the synthetic data. Same columns |
| One or more **synthetic** CSVs | Same columns as train, including the label. Usually contains only minority-class rows, which is fine |
| Label column name | Default `label` |

If the user has no held-out test set, split the real data first (stratified, e.g. 70/30, seed 42) **before** any synthetic data is generated from it; say so if the synthetic data was already generated from all the real rows, because the test score is then optimistic.

## Process

1. **Set up.** Scripts are in `scripts/` next to this file. They import `synthselector`; if it isn't installed they use the copy bundled in `lib/`, and if neither exists, clone it (`git clone https://github.com/neurotabs/MLDS`) and set `PYTHONPATH` to the clone, or set `MLDS_REPO` to the clone's path. Needs pandas, numpy, scikit-learn.
2. **Check inputs first:**
   ```bash
   python scripts/mlds_check.py --train train.csv --test test.csv \
       --synthetic SMOTE=smote.csv CTGAN=ctgan.csv --label label
   ```
   Fix every `ERROR` before ranking. Take `WARN`s seriously: non-numeric columns are coerced to 0 by the evaluator, so encode categoricals first (same encoding for real and synthetic).
3. **Rank generators:**
   ```bash
   python scripts/mlds_rank.py --train train.csv --test test.csv \
       --synthetic SMOTE=smote.csv CTGAN=ctgan.csv TVAE=tvae.csv \
       --label label --top-k 3 --density --out mlds_out
   ```
   Writes `mlds_out/ranking.csv` (aggregate), `per_model.csv` (every classifier × generator), `density.csv` (with `--density`) and `ranking.json` (machine-readable, includes `top_k`). Prints a Markdown summary.
   Options: `--weights 0.4 0.3 0.3` (F1 AUC G-Mean), `--models RF,KNN` (subset of the panel, faster), `--seed 42`.
4. **Balance (if the user wants a training set):**
   ```bash
   python scripts/mlds_balance.py --train train.csv \
       --synthetic SMOTE=smote.csv CTGAN=ctgan.csv TVAE=tvae.csv \
       --ranking mlds_out/ranking.json --label label --out balanced_train.csv
   ```
   Uses the `top_k` from the ranking (or `--generators A,B` explicitly). Balances every non-majority class up to the majority count. Writes the balanced CSV and `balanced_train.allocation.json` (rows drawn per generator). Add `--keep-source` to keep a `source` column (real or generator name).
5. **Report** (see below).

For Python use instead of the CLI scripts, see `references/api.md`.

## Reporting results

- Lead with the **aggregate ranking**: generator, MeanRank, MeanWeightedScore, TimesTop3, and the selected top-k.
- Say how many classifiers agreed (TimesTop3) and call out disagreement: a generator that is first for RF but last for KNN is not a robust pick.
- Report the **baseline** (real train only) the scripts compute, and whether each generator beats it. A generator that doesn't beat real-only should not be used, even if it ranks first.
- Treat small differences as ties. With a small test set (under ~100 rows) a 0.01–0.02 difference in composite is noise; say so.
- If density was computed, contrast it with utility: high utility + low density suggests the generator helps by adding off-manifold variety; high density + low utility suggests near-copies of real rows.
- For balancing, report the budget, the per-generator allocation and whether any shortfall was redistributed.

## Rules

- **Never** let test rows leak into training or into generator fitting. Ranking on the data the generators were trained on is invalid.
- Synthetic rows are not new patients/samples: never report the balanced set's size as extra sample size, and keep it labelled as synthetic-augmented.
- The composite score is computed from **raw** metric values (the per-classifier min-max columns `*_norm` are reported but not used in the score). Describe it that way.
- Don't send raw rows anywhere. All computation is local; summaries shown to the user should be aggregate metrics.
- If a run fails because a synthetic pool is too small for balancing, report the shortfall and suggest generating more rows; don't silently shrink the target.
