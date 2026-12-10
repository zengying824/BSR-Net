"""Extract and verify the S3DIS aligned dataset.

Usage:
    python scripts/prepare_s3dis.py --zip "D:/My/22/数据集/公开数据集/Stanford3dDataset_v1.2_Aligned_Version.zip"

Extracts the archive in place (into the same directory) and prints a summary
of the areas / rooms / point counts so you can confirm the download is intact.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"extracting {zip_path.name} -> {dest} ...")
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        for i, m in enumerate(members, 1):
            zf.extract(m, dest)
            if i % 5000 == 0:
                print(f"  {i}/{len(members)} files")
    print(f"extracted {len(members)} entries")


def summarize(root: Path) -> None:
    total_pts = 0
    print("\n=== S3DIS summary ===")
    for area in sorted(root.glob("Area_*")):
        # Room-level clouds only (skip the per-object Annotations/ files).
        txts = [p for p in area.rglob("*.txt") if "Annotations" not in p.parts]
        pts = sum(
            sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) for p in txts
        )
        total_pts += pts
        print(f"  {area.name}: {len(txts)} rooms, {pts:,} points")
    print(f"  TOTAL: {total_pts:,} points")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=str, required=True, help="path to the S3DIS zip")
    ap.add_argument("--dest", type=str, default=None, help="extraction dir (default: zip's dir)")
    ap.add_argument("--extract-only", action="store_true")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.exists():
        sys.exit(f"zip not found: {zip_path}")
    dest = Path(args.dest) if args.dest else zip_path.parent

    extract(zip_path, dest)

    root = dest / zip_path.stem  # e.g. .../Stanford3dDataset_v1.2_Aligned_Version
    if not root.exists():
        # some archives extract without a top-level folder; look for Area_*
        root = dest
    summarize(root)


if __name__ == "__main__":
    main()
