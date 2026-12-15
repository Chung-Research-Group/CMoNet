#!/usr/bin/env python3
"""Build the data folder that CGCNN's CIFData reads: id_prop.csv (mof_id, target; two columns, no header),
atom_init.json and one CIF per structure (symbolic links; --copy copies the files).

Usage
    python prepare_cgcnn_data.py \\
        --cif_dir      <folder with the CIFs> \\
        --label_file   data/labels.csv \\
        --split_file   data/splits/split_group/cv5_folds/split_fold0.json \\
        --atom_init    cgcnn/data/sample-classification/atom_init.json \\
        --outdir       data/inputs/bench/cgcnn_root
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    """Write the data folder CGCNN reads (id_prop.csv, atom_init.json, CIF links)."""
    p = argparse.ArgumentParser(
        description="Build a CGCNN-compatible data directory",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cif_dir", required=True)
    p.add_argument("--label_file", required=True,
                   help="CSV with mof_id and label columns (with header)")
    p.add_argument("--split_file", required=True,
                   help="split.json with the train/val/test lists")
    p.add_argument("--atom_init", required=True,
                   help="atom_init.json of the CGCNN repository")
    p.add_argument("--outdir", default="data/inputs/bench/cgcnn_root")
    p.add_argument("--id_col", default="mof_id")
    p.add_argument("--label_col", default=None,
                   help="default: the first column that is not id_col")
    p.add_argument("--copy", action="store_true",
                   help="copy instead of symbolic links (if the file system does not allow links)")
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # --------- labels ----------
    with open(args.label_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"[STOP] empty label file: {args.label_file}")
        return 2
    cols = list(rows[0].keys())
    if args.id_col not in cols:
        print(f"[STOP] no column '{args.id_col}'; columns: {cols}")
        return 2
    label_col = args.label_col or next(c for c in cols if c != args.id_col)
    print(f"label file  {len(rows)} rows,  id='{args.id_col}',  label='{label_col}'")

    labels = {r[args.id_col]: r[label_col] for r in rows}

    # --------- split ----------
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    wanted = []
    for k in ("train", "val", "test"):
        if k not in split:
            print(f"[STOP] no '{k}' in split.json")
            return 2
        wanted += list(split[k])
    print(f"split      train {len(split['train'])} / "
          f"val {len(split['val'])} / test {len(split['test'])}"
          f"  = {len(wanted)}")

    dup = len(wanted) - len(set(wanted))
    if dup:
        print(f"[STOP] {dup} duplicated ids in the split")
        return 2

    # --------- CIF links ----------
    cif_dir = Path(args.cif_dir).resolve()
    missing, linked = [], 0
    for mid in wanted:
        src = cif_dir / f"{mid}.cif"
        if not src.exists():
            missing.append(mid)
            continue
        dst = out / f"{mid}.cif"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.copy:
            shutil.copy(src, dst)
        else:
            os.symlink(src, dst)
        linked += 1
    if missing:
        print(f"[STOP] {len(missing)} structures without CIF")
        for m in missing[:5]:
            print(f"        {m}")
        return 2
    print(f"CIF        {linked} {'copied' if args.copy else 'linked'}")

    # --------- id_prop.csv ----------
    # CGCNN expects a two-column CSV without header; rows are written in split order (easier index matching)
    # [EN] CGCNN expects a headerless two-column CSV.
    no_label = [m for m in wanted if m not in labels]
    if no_label:
        print(f"[STOP] {len(no_label)} structures without label: {no_label[:5]}")
        return 2

    with open(out / "id_prop.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for mid in wanted:
            w.writerow([mid, labels[mid]])
    print(f"id_prop.csv  {len(wanted)} rows")

    # --------- atom_init.json ----------
    shutil.copy(args.atom_init, out / "atom_init.json")
    print(f"atom_init.json  copied")

    # --------- label distribution ----------
    from collections import Counter
    for name in ("train", "val", "test"):
        c = Counter(labels[m] for m in split[name])
        tot = sum(c.values())
        dist = "  ".join(f"{k}:{v} ({100*v/tot:.1f}%)" for k, v in sorted(c.items()))
        print(f"  {name:5s} {tot:5d}   {dist}")

    print()
    print(f"done: {out}/")
    print("  use this folder as root_dir of CGCNN CIFData")
    return 0


if __name__ == "__main__":
    sys.exit(main())
