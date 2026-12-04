#!/usr/bin/env python3
"""Prepare CIFs and labels for moftransformer's prepare_data while keeping our train/val/test split."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

SUFFIXES = (".cif", ".graphdata", ".grid", ".griddata16")


def stage_pre(args) -> int:
    """Link CIFs and write labels before moftransformer preprocessing."""
    out = Path(args.root_cifs)

    with open(args.label_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    if args.id_col not in cols:
        print(f"[STOP] column '{args.id_col}' not found. Available columns: {cols}")
        return 2
    lab_col = args.label_col or next(c for c in cols if c != args.id_col)
    labels = {r[args.id_col]: int(float(r[lab_col])) for r in rows}
    print(f"{len(labels)} labels  (column '{lab_col}')")

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    for k in ("train", "val", "test"):
        if k not in split:
            print(f"[STOP] '{k}' missing in split.json")
            return 2
    if args.limit:
        split = {k: v[:args.limit] for k, v in split.items()}
        print(f"  --limit {args.limit} applied")
    wanted = [m for k in ("train", "val", "test") for m in split[k]]
    print(f"split  train {len(split['train'])} / val {len(split['val'])} "
          f"/ test {len(split['test'])}  = {len(wanted)}")

    if out.exists():
        print(f"clearing existing {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cif_dir = Path(args.cif_dir).resolve()
    missing = []
    for mid in wanted:
        src = cif_dir / f"{mid}.cif"
        if not src.exists():
            missing.append(mid)
            continue
        dst = out / f"{mid}.cif"
        if args.copy:
            shutil.copy(src, dst)
        else:
            os.symlink(src, dst)
    if missing:
        print(f"\n[STOP] CIF not found for {len(missing)} structures: {missing[:5]}")
        return 2
    print(f"CIF  {len(wanted)} {'copied' if args.copy else 'linked'} "
          f"-> {out}/ (top level)")

    no_label = [m for m in wanted if m not in labels]
    if no_label:
        print(f"\n[STOP] {len(no_label)} structures without a label: {no_label[:5]}")
        return 2
    raw = {m: labels[m] for m in wanted}
    (out / f"raw_{args.downstream}.json").write_text(
        json.dumps(raw, indent=1), encoding="utf-8")
    print(f"labels saved  {out}/raw_{args.downstream}.json   {len(raw)}")

    for name in ("train", "val", "test"):
        c = Counter(labels[m] for m in split[name])
        tot = sum(c.values())
        dist = "  ".join(f"{k}:{v} ({100*v/tot:.1f}%)"
                         for k, v in sorted(c.items()))
        print(f"  {name:5s} {tot:5d}  {dist}")

    print()
    print("Next step: preprocessing (several hours)")
    print("  mkdir -p logs")
    print("  nohup python -c \"")
    print("  from moftransformer.utils import prepare_data")
    print(f"  prepare_data('{out}', '{args.root_dataset}', "
          f"downstream='{args.downstream}')")
    print("  \" > logs/prepare.log 2>&1 &")
    print()
    print(f"  Output goes to {args.root_dataset}/total/.")
    print("  Check after 5 minutes:")
    print(f"    ls {args.root_dataset}/total/*.griddata16 2>/dev/null | wc -l")
    return 0


def stage_post(args) -> int:
    """Write per-split label JSONs for the structures that preprocessed successfully."""
    root = Path(args.root_dataset)
    total = root / "total"
    if not total.exists():
        print(f"[STOP] {total} not found. Run the preprocessing first.")
        return 2

    ok = set()
    for cif in total.glob("*.cif"):
        if all(cif.with_suffix(s).exists() for s in SUFFIXES):
            ok.add(cif.stem)
    n_cif = sum(1 for _ in total.glob("*.cif"))
    print(f"total/  {n_cif} CIFs,  {len(ok)} preprocessed successfully")
    if n_cif != len(ok):
        print(f"  {n_cif - len(ok)} failed; these structures are dropped from the split")

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))

    print()
    moved = {}
    for name in ("train", "val", "test"):
        d = root / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        ids = [m for m in split[name] if m in ok]
        for mid in ids:
            for s in SUFFIXES:
                src = (total / f"{mid}{s}").resolve()
                dst = d / f"{mid}{s}"
                if args.copy:
                    shutil.copy(src, dst)
                else:
                    os.symlink(src, dst)
        moved[name] = ids
        lost = len(split[name]) - len(ids)
        print(f"  {name:5s} {len(ids):5d}" +
              (f"   ({lost} excluded: preprocessing failed)" if lost else ""))

    raw_path = Path(args.root_cifs) / f"raw_{args.downstream}.json"
    if not raw_path.exists():
        print(f"\n[STOP] {raw_path} not found")
        return 2
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw = {k.replace(".cif", ""): v for k, v in raw.items()}

    print()
    for name in ("train", "val", "test"):
        js = {m: raw[m] for m in moved[name] if m in raw}
        (root / f"{name}_{args.downstream}.json").write_text(
            json.dumps(js), encoding="utf-8")
        c = Counter(js.values())
        tot = sum(c.values())
        dist = "  ".join(f"{k}:{v} ({100*v/tot:.1f}%)"
                         for k, v in sorted(c.items())) if tot else "-"
        print(f"  {name}_{args.downstream}.json  {len(js):5d}   {dist}")

    print()
    print(f"done: {root}/")
    print()
    print("check")
    print(f"  ls {root}/train/*.griddata16 | wc -l")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Keep our split when using moftransformer's prepare_data",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stage", required=True, choices=["pre", "post"])
    p.add_argument("--cif_dir", help="required for stage pre")
    p.add_argument("--label_file", help="required for stage pre")
    p.add_argument("--split_file", required=True)
    p.add_argument("--root_cifs", default="data/benchmark/pmt_cifs")
    p.add_argument("--root_dataset", default="data/benchmark/pmt_prepared")
    p.add_argument("--downstream", default="hydrophobicity")
    p.add_argument("--id_col", default="mof_id")
    p.add_argument("--label_col", default=None)
    p.add_argument("--copy", action="store_true",
                   help="copy instead of symlinking")
    p.add_argument("--limit", type=int, default=0,
                   help="for testing: only this many per split")
    args = p.parse_args()

    if args.stage == "pre":
        if not args.cif_dir or not args.label_file:
            print("[STOP] stage pre requires --cif_dir and --label_file")
            return 2
        return stage_pre(args)
    return stage_post(args)


if __name__ == "__main__":
    sys.exit(main())
