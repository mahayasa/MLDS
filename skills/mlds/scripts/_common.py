"""Shared helpers for the MLDS skill scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent.parent


def import_synthselector():
    """Import synthselector: installed package first, then the bundled copy in lib/."""
    try:
        import synthselector  # noqa: F401
    except ImportError:
        candidates = [Path(p) for p in [os.environ.get("MLDS_REPO", "")] if p] + [SKILL_DIR / "lib"]
        found = next((c for c in candidates if (c / "synthselector" / "__init__.py").is_file()), None)
        if found is None:
            sys.exit(
                "synthselector is not installed and no bundled copy was found.\n"
                "Get it with:  git clone https://github.com/neurotabs/MLDS\n"
                "then set MLDS_REPO (or PYTHONPATH) to the cloned folder."
            )
        sys.path.insert(0, str(found))
    import synthselector

    return synthselector


def parse_synthetic(items: list[str]) -> dict[str, Path]:
    """Parse NAME=PATH pairs. A bare PATH uses the file stem as the name."""
    out: dict[str, Path] = {}
    for item in items:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = Path(item).stem, item
        if name in out:
            sys.exit(f"Duplicate synthetic name: {name}")
        out[name] = Path(path)
    return out


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_all(train: str, test: str | None, synthetic: list[str]):
    tr = read_table(Path(train))
    te = read_table(Path(test)) if test else None
    syn = {name: read_table(p) for name, p in parse_synthetic(synthetic).items()}
    return tr, te, syn


def align_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reorder df to the reference column order (callers check the sets match)."""
    return df[columns]


def df_to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(digits)
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)
