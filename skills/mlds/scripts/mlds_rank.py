"""Rank synthetic data generators with MLDS (classifier panel + optional density score).

Usage:
    python mlds_rank.py --train train.csv --test test.csv \
        --synthetic SMOTE=smote.csv CTGAN=ctgan.csv TVAE=tvae.csv \
        --label label --top-k 3 --density --out mlds_out

Writes to --out: ranking.csv, per_model.csv, baseline.csv, density.csv (with --density)
and ranking.json. Prints a Markdown summary to stdout.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from _common import df_to_markdown, import_synthselector, load_all
from mlds_check import check


def encode_labels(train, test, syn, label):
    """Map non-integer labels to 0..n-1 consistently across all files."""
    if pd.api.types.is_integer_dtype(train[label]):
        return None
    classes = sorted(pd.concat([train[label], test[label]] + [d[label] for d in syn.values()]).astype(str).unique())
    mapping = {c: i for i, c in enumerate(classes)}
    for df in [train, test, *syn.values()]:
        df[label] = df[label].astype(str).map(mapping)
    return mapping


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--synthetic", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--label", default="label")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--weights", nargs=3, type=float, default=[0.4, 0.3, 0.3], metavar=("F1", "AUC", "GMEAN"))
    p.add_argument("--models", help="Comma-separated subset of SVM,KNN,DT,RF,LGB,XGB")
    p.add_argument("--density", action="store_true", help="Also compute the model-free density score")
    p.add_argument("-k", "--neighbors", type=int, default=5, help="k for the density score")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="mlds_out")
    p.add_argument("--skip-check", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    ss = import_synthselector()
    train, test, syn = load_all(a.train, a.test, a.synthetic)

    if not a.skip_check:
        errors = [m for lv, m in check(train, test, syn, a.label) if lv == "ERROR"]
        if errors:
            print("Input check failed:\n" + "\n".join(f"  ERROR {m}" for m in errors), file=sys.stderr)
            return 1

    cols = list(train.columns)
    test = test[cols].copy()
    syn = {n: d[cols].copy() for n, d in syn.items()}
    label_map = encode_labels(train, test, syn, a.label)

    classifiers = ss.get_default_classifiers(a.seed)
    if a.models:
        wanted = [m.strip() for m in a.models.split(",") if m.strip()]
        missing = [m for m in wanted if m not in classifiers]
        if missing:
            print(f"Unknown or unavailable models: {missing}. Available: {list(classifiers)}", file=sys.stderr)
            return 1
        classifiers = {m: classifiers[m] for m in wanted}

    weights = {"F1": a.weights[0], "AUC": a.weights[1], "GMean": a.weights[2]}
    ev = ss.SyntheticEvaluator(train, test, label_col=a.label, classifiers=classifiers,
                               weights=weights, random_state=a.seed)
    ev.add_many(syn)
    result = ev.run()

    # per-model table
    rows = []
    for model, df in result.model_dfs.items():
        for rank, (gen, r) in enumerate(df.iterrows(), start=1):
            rows.append({"Model": model, "Generator": gen, "Rank": rank, "F1": r["F1"], "AUC": r["AUC"],
                         "GMean": r["GMean"], "WeightedScore": r["WeightedScore"]})
    per_model = pd.DataFrame(rows)

    # baseline: real train only, same classifiers and weights
    base = ev._evaluate_one(train.iloc[0:0])
    baseline = pd.DataFrame(base).T
    baseline["WeightedScore"] = (weights["F1"] * baseline["F1"] + weights["AUC"] * baseline["AUC"]
                                 + weights["GMean"] * baseline["GMean"])
    baseline.index.name = "Model"

    agg = result.aggregate_rankings()
    agg.index.name = "Generator"
    # how much each generator beats real-only, averaged over classifiers
    gain = per_model.assign(Baseline=per_model["Model"].map(baseline["WeightedScore"]))
    gain["Gain"] = gain["WeightedScore"] - gain["Baseline"]
    agg["MeanGainVsRealOnly"] = gain.groupby("Generator")["Gain"].mean()
    agg["BeatsRealOnly"] = gain.groupby("Generator")["Gain"].apply(lambda g: int((g > 0).sum()))
    agg["NModels"] = len(classifiers)
    for c in ("TimesTop3", "BeatsRealOnly", "NModels"):
        agg[c] = agg[c].astype(int)
    # tie-break equal mean ranks by mean composite score
    agg = agg.sort_values(["MeanRank", "MeanWeightedScore"], ascending=[True, False])
    top_k = agg.index[: a.top_k].tolist()

    density = None
    if a.density:
        de = ss.DensityEvaluator(train, target_col=a.label, k=a.neighbors)
        de.add_many(syn)
        density = de.run()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / "ranking.csv")
    per_model.to_csv(out / "per_model.csv", index=False)
    baseline.to_csv(out / "baseline.csv")
    if density is not None:
        density.to_csv(out / "density.csv")
    payload = {
        "top_k": top_k,
        "label": a.label,
        "label_mapping": label_map,
        "weights": weights,
        "models": list(classifiers),
        "n_train": len(train),
        "n_test": len(test),
        "ranking": agg.reset_index().to_dict(orient="records"),
        "baseline_real_only": baseline.reset_index().to_dict(orient="records"),
        "density": density.to_dict(orient="records") if density is not None else None,
        "synthetic_files": {n: str(p) for n, p in zip(syn, [s.split("=", 1)[-1] for s in a.synthetic])},
    }
    (out / "ranking.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    print(f"## MLDS generator ranking\n")
    print(f"Train {len(train)} rows, test {len(test)} rows, classifiers: {', '.join(classifiers)}. "
          f"Weights F1/AUC/G-Mean = {a.weights[0]}/{a.weights[1]}/{a.weights[2]}.\n")
    print(df_to_markdown(agg))
    print(f"\n**Top-{a.top_k}:** {', '.join(top_k)}\n")
    print("### Baseline (real train only)\n")
    print(df_to_markdown(baseline))
    if density is not None:
        print("\n### Density score (model-free)\n")
        print(df_to_markdown(density))
    print(f"\nFiles written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
