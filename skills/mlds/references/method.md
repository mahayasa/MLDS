# MLDS method details

## Phase 1: train and measure
For each synthetic dataset S:
- Training set = real train ∪ S (rows concatenated; non-numeric values coerced to NaN then 0).
- Each classifier in the panel is cloned and fitted. Default panel: SVM (scaled, RBF), KNN (scaled, k=5), Decision Tree, Random Forest (100 trees), plus LightGBM and XGBoost when installed.
- Predictions on the real test set give:
  - **F1**: macro-averaged F1.
  - **AUC**: ROC-AUC; binary uses the positive-class probability, multiclass uses macro one-vs-rest.
  - **G-Mean**: geometric mean of per-class recalls (n-th root of their product). It is 0 if any class is never predicted correctly, which makes it a strict check of minority-class performance.

## Phase 2: composite score
`WeightedScore = w_F1·F1 + w_AUC·AUC + w_G·GMean`, with defaults 0.4 / 0.3 / 0.3.
The evaluator also stores per-classifier min-max normalised columns (`F1_norm`, `AUC_norm`, `GMean_norm`) but the score uses **raw** values. (Repo README says normalised; the code does not. Report it as raw.)

## Phase 3: aggregate and select
- Within each classifier, generators are ranked by WeightedScore (1 = best).
- `MeanRank` = mean of those ranks across classifiers (lower is better).
- `MeanWeightedScore` = mean composite across classifiers.
- `TimesTop3` = number of classifiers where the generator ranked in the top 3.
- Top-k = the k generators with the lowest MeanRank (`mlds_rank.py` breaks ties by higher MeanWeightedScore).

The skill's `mlds_rank.py` adds:
- `MeanGainVsRealOnly`: mean (WeightedScore − real-only WeightedScore) across classifiers.
- `BeatsRealOnly`: number of classifiers where the generator beat real-only training.

## Balanced Union Sampling
For each class c smaller than the majority class (count N_maj):
1. budget = N_maj − n_real(c)
2. quota = budget // k for each of the k chosen generators
3. allocation = min(quota, rows of class c that generator has); the shortfall is handed out to generators with spare rows
4. rows are drawn without replacement inside each generator's allocation (seeded)
5. result = real rows of c + drawn synthetic rows
If all pools together can't cover the budget, it fails rather than silently under-balancing.
Note: `budget // k` can leave up to k−1 rows of the budget for the redistribution loop; that is expected.

## Density score (model-free)
- Real and synthetic features are label-encoded (categories learned from real) and standard-scaled using real statistics.
- For each real point, radius = distance to its k-th nearest real neighbour.
- Score = (number of (synthetic point, real ball) containments) / (k × M), M = synthetic rows.
- Around 1 means synthetic points sit in real-data density like real points do; much lower means off-manifold or mode-dropping; much higher means points crowd dense regions (possible near-copies).
- Cost is O(M × N) in Python loops; slow for tens of thousands of rows. Subsample first.

## Interpreting with small data
The T2D example has 81 train and 35 test rows. With so few test rows, one misclassification moves F1/G-Mean by ~0.03. Use mean rank plus TimesTop3 for robustness, and don't claim a winner from small composite gaps.
