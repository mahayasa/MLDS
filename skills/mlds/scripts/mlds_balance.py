"""Build a balanced training set with Balanced Union Sampling over the top-k generators.

Usage:
    python mlds_balance.py --train train.csv \
        --synthetic SMOTE=smote.csv CTGAN=ctgan.csv TVAE=tvae.csv \
        --ranking mlds_out/ranking.json --label label --out balanced_train.csv

    # or choose generators explicitly
    python mlds_balance.py ... --generators SMOTE,CTGAN

Every class smaller than the majority class is topped up to the majority count with
synthetic rows of that class, drawn with an equal quota per generator (shortfall
redistributed to generators with spare rows). Writes the balanced CSV and
<out>.allocation.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from _common import import_synthselector, load_all


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--synthetic", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--label", default="label")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ranking", help="ranking.json from mlds_rank.py (uses its top_k)")
    g.add_argument("--generators", help="Comma-separated generator names to use")
    p.add_argument("--top-k", type=int, help="Override how many ranked generators to use")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-source", action="store_true", help="Keep a 'source' column (real or generator name)")
    p.add_argument("--out", default="balanced_train.csv")
    a = p.parse_args(argv)

    ss = import_synthselector()
    train, _, syn = load_all(a.train, None, a.synthetic)
    label = a.label
    if label not in train.columns:
        print(f"train has no label column '{label}'", file=sys.stderr)
        return 1

    if a.ranking:
        info = json.loads(Path(a.ranking).read_text(encoding="utf-8"))
        ordered = [r["Generator"] for r in info["ranking"]]
        chosen = ordered[: a.top_k] if a.top_k else info["top_k"]
    else:
        chosen = [s.strip() for s in a.generators.split(",") if s.strip()]
    missing = [c for c in chosen if c not in syn]
    if missing:
        print(f"Generators {missing} were not given with --synthetic (have {list(syn)})", file=sys.stderr)
        return 1

    cols = list(train.columns)
    for name in chosen:
        if set(syn[name].columns) != set(cols):
            print(f"[{name}] columns differ from train", file=sys.stderr)
            return 1

    counts = train[label].value_counts()
    majority_class, n_major = counts.idxmax(), int(counts.max())
    parts = [train.assign(source="real")]
    report = {"generators": chosen, "majority_class": str(majority_class), "n_majority": n_major, "classes": {}}

    for cls, n in counts.items():
        if cls == majority_class or n >= n_major:
            continue
        real_c = train[train[label] == cls][cols]
        pools = {name: syn[name][syn[name][label] == cls][cols].reset_index(drop=True) for name in chosen}
        pools = {k: v for k, v in pools.items() if len(v)}
        if not pools:
            print(f"No synthetic rows of class {cls} in {chosen}", file=sys.stderr)
            return 1
        try:
            res = ss.balanced_union_sampling(real_c, pools, n_majority=n_major, random_state=a.seed)
        except ValueError as e:
            print(f"Class {cls}: {e}", file=sys.stderr)
            return 1
        sample = res.synthetic_sample.rename(columns={"__source_generator__": "source"})
        parts.append(sample)
        report["classes"][str(cls)] = {
            "n_real": int(n),
            "budget": res.budget,
            "requested_quota": res.requested_quota,
            "allocation": res.allocation,
            "shortfall_redistributed": res.shortfall_redistributed,
        }

    balanced = pd.concat(parts, ignore_index=True)
    if not a.keep_source:
        balanced = balanced.drop(columns=["source"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    balanced.to_csv(out, index=False)
    report["final_class_counts"] = {str(k): int(v) for k, v in balanced[label].value_counts().items()}
    report["n_rows"] = len(balanced)
    report["n_synthetic_rows"] = len(balanced) - len(train)
    alloc_path = out.with_suffix(".allocation.json")
    alloc_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("## Balanced Union Sampling\n")
    print(f"Generators: {', '.join(chosen)}. Majority class {majority_class} = {n_major} rows.\n")
    for cls, r in report["classes"].items():
        print(f"- Class {cls}: {r['n_real']} real + {r['budget']} synthetic; allocation {r['allocation']}"
              + (f"; {r['shortfall_redistributed']} redistributed" if r["shortfall_redistributed"] else ""))
    print(f"\nFinal class counts: {report['final_class_counts']} "
          f"({report['n_synthetic_rows']} synthetic of {report['n_rows']} rows)")
    print(f"Wrote {out.resolve()} and {alloc_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
