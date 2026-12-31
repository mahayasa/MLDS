"""Build a self-contained, uploadable MLDS skill.

Copies skills/mlds plus a bundled copy of the synthselector package (into lib/)
to dist/mlds/ and zips it as dist/mlds-skill.zip.

    python skills/build_skill.py            # build dist/mlds/ and dist/mlds-skill.zip
    python skills/build_skill.py --install  # also copy into ~/.claude/skills/mlds (Claude Code)
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "skills" / "mlds"
PKG = ROOT / "synthselector"
DIST = ROOT / "dist"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "mlds_out*", "*.egg-info")


def build() -> Path:
    out = DIST / "mlds"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out, ignore=IGNORE)
    shutil.copytree(PKG, out / "lib" / "synthselector", ignore=IGNORE)
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")

    zpath = DIST / "mlds-skill.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(DIST).as_posix())  # zip root folder: mlds/
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--install", action="store_true", help="Copy the built skill to ~/.claude/skills/mlds")
    a = p.parse_args()
    out = build()
    print(f"Built {out} and {DIST / 'mlds-skill.zip'}")
    if a.install:
        dest = Path.home() / ".claude" / "skills" / "mlds"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(out, dest)
        print(f"Installed to {dest}")


if __name__ == "__main__":
    main()
