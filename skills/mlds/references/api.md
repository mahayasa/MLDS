# synthselector Python API

```python
import pandas as pd
from synthselector import (
    SyntheticEvaluator, DensityEvaluator, balanced_union_sampling, get_default_classifiers,
)

train = pd.read_csv("train.csv")   # has 'label'
test = pd.read_csv("test.csv")
syn = {"SMOTE": pd.read_csv("smote.csv"), "CTGAN": pd.read_csv("ctgan.csv")}

# Rank
ev = SyntheticEvaluator(train, test, label_col="label",
                        weights={"F1": 0.4, "AUC": 0.3, "GMean": 0.3})
ev.add_many(syn)
res = ev.run()
agg = res.aggregate_rankings()      # MeanRank, MeanWeightedScore, TimesTop3
res.model_dfs["RF"]                 # per-classifier table
res.best_synthetic("RF")
res.summary()                       # per-classifier averages

# Custom panel
from sklearn.linear_model import LogisticRegression
ev = SyntheticEvaluator(train, test, classifiers={"LR": LogisticRegression(max_iter=500)})

# Density
de = DensityEvaluator(train, target_col="label", k=5)
de.add_many(syn)
de.run()                            # Rank, Generator, Density_Score

# Balance the minority class with the top-2 generators
top = agg.index[:2].tolist()
minority = train["label"].value_counts().idxmin()
n_major = train["label"].value_counts().max()
pools = {g: syn[g][syn[g]["label"] == minority] for g in top}
out = balanced_union_sampling(train[train["label"] == minority], pools, n_majority=n_major, random_state=42)
balanced = pd.concat([train[train["label"] != minority], out.augmented_minority.drop(columns="__source_generator__")])
out.allocation, out.budget, out.shortfall_redistributed
```

Requirements and gotchas:
- Labels must be integer-castable (`astype(int)`); `mlds_rank.py` encodes string labels for you.
- Test features must be numeric (they are passed with `.values`, no coercion).
- Test columns must be in the same order as train; the scripts reorder for you.
