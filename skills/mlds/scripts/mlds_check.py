"""Pre-flight checks for MLDS inputs.

Usage:
    python mlds_check.py --train train.csv --test test.csv \
        --synthetic SMOTE=smote.csv CTGAN=ctgan.csv --label label

Prints ERROR / WARN / OK lines. Exit code 1 if any ERROR.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from _common import load_all


def check(train: pd.DataFrame, test: pd.DataFrame | None, syn: dict[str, pd.DataFrame], label: str) -> list[tuple[str, str]]:
    msgs: list[tuple[str, str]] = []
    E = lambda m: msgs.append(("ERROR", m))  # noqa: E731
    W = lambda m: msgs.append(("WARN", m))  # noqa: E731
    O = lambda m: msgs.append(("OK", m))  # noqa: E731

    if label not in train.columns:
        E(f"train has no label column '{label}'. Columns: {list(train.columns)[:10]}...")
        return msgs
    cols = set(train.columns)
    counts = train[label].value_counts()
    O(f"train: {train.shape[0]} rows, {train.shape[1] - 1} features, classes {counts.to_dict()}")
    if counts.size < 2:
        E("train has fewer than 2 classes")
    if counts.min() < 5:
        W(f"smallest class in train has only {counts.min()} rows; metrics will be unstable")

    if test is not None:
        if set(test.columns) != cols:
            E(f"test columns differ from train: missing {sorted(cols - set(test.columns))[:5]}, "
              f"extra {sorted(set(test.columns) - cols)[:5]}")
        else:
            tc = test[label].value_counts()
            O(f"test: {test.shape[0]} rows, classes {tc.to_dict()}")
            if set(tc.index) != set(counts.index):
                W("test and train have different class sets; AUC may fail or be misleading")
            if test.shape[0] < 50:
                W(f"test has {test.shape[0]} rows; treat composite differences under ~0.02 as ties")
            overlap = pd.merge(train.drop_duplicates(), test.drop_duplicates(), how="inner")
            if len(overlap):
                W(f"{len(overlap)} identical rows appear in both train and test (leakage: inflates every "
                  "score, including real-only; rankings stay comparable but absolute scores are optimistic)")
            non_num = test.drop(columns=[label]).select_dtypes(exclude="number").columns.tolist()
            if non_num:
                E(f"test has non-numeric feature columns {non_num[:5]}; the evaluator needs numeric test "
                  "features. Encode categoricals (same encoding in all files) first")

    non_num = train.drop(columns=[label]).select_dtypes(exclude="number").columns.tolist()
    if non_num:
        W(f"train has non-numeric columns {non_num[:5]}; the evaluator coerces them to 0. Encode them first")
    if train.isna().any().any():
        W(f"train has {int(train.isna().sum().sum())} missing values; the evaluator fills them with 0")

    if not syn:
        E("no synthetic datasets given")
    for name, df in syn.items():
        if set(df.columns) != cols:
            E(f"[{name}] columns differ from train: missing {sorted(cols - set(df.columns))[:5]}, "
              f"extra {sorted(set(df.columns) - cols)[:5]}")
            continue
        sc = df[label].value_counts().to_dict()
        unknown = set(sc) - set(counts.index)
        if unknown:
            E(f"[{name}] has labels not in train: {sorted(unknown)}")
        dup_real = len(pd.merge(df.drop_duplicates(), train.drop_duplicates(), how="inner"))
        msg = f"[{name}] {df.shape[0]} rows, classes {sc}"
        if dup_real:
            W(msg + f"; {dup_real} rows are exact copies of real train rows")
        else:
            O(msg)
        if test is not None and set(test.columns) == cols:
            dup_test = len(pd.merge(df.drop_duplicates(), test.drop_duplicates(), how="inner"))
            if dup_test:
                E(f"[{name}] {dup_test} rows are exact copies of test rows (generator saw the test set?)")
    return msgs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--test")
    p.add_argument("--synthetic", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--label", default="label")
    a = p.parse_args(argv)

    train, test, syn = load_all(a.train, a.test, a.synthetic)
    msgs = check(train, test, syn, a.label)
    for level, m in msgs:
        print(f"{level:5s} {m}")
    n_err = sum(1 for lv, _ in msgs if lv == "ERROR")
    print(f"\n{n_err} error(s), {sum(1 for lv, _ in msgs if lv == 'WARN')} warning(s)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
