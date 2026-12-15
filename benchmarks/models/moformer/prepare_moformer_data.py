#!/usr/bin/env python3
"""Convert MOFid strings to MOFormer input CSVs (train/val/test) following a given split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def to_moformer(raw: str):
    """Convert a MOFid string to the MOFormer '<smiles>&&<topo>.catN' format."""
    if not raw or str(raw).strip().lower() in ("nan", "", "none"):
        return None, "no_mofid"
    s = str(raw).split(";")[0].strip()
    if " MOFid-v" not in s:
        return None, "no_mofid_tag"
    smiles, tail = s.split(" MOFid-v", 1)
    smiles = smiles.strip()
    if not smiles or smiles.upper().startswith("ERROR"):
        return None, "no_smiles"

    parts = tail.split(".")
    if len(parts) < 3:
        return None, "no_topology"
    topo, cat = parts[1], parts[2]
    if not topo:
        return None, "no_topology"

    if topo.upper() in ("ERROR", "UNKNOWN"):
        return f"{smiles}&&{topo.upper()}.{cat}", "ok_unknown_topology"
    if topo.upper() in ("NA", "TODO"):
        return None, "topology_unknown"
    return f"{smiles}&&{topo}.{cat}", "ok"


def main() -> int:
    """Write the MOFid files MOFormer reads for one split."""
    p = argparse.ArgumentParser(
        description="Build the MOFid CSV MOFormer expects",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True,
                   help="CoRE MOF CSV with a mofid-v1 (and optionally mofid-v2) column")
    p.add_argument("--label_file", required=True)
    p.add_argument("--split_file", required=True)
    p.add_argument("--outdir", default="data/benchmark/moformer")
    p.add_argument("--id_col", default="coreid")
    p.add_argument("--label_id_col", default="mof_id")
    p.add_argument("--label_col", default=None)
    p.add_argument("--strict", action="store_true",
                   help="abort if any structure has no MOFid")
    p.add_argument("--mofid_col", default="mofid-v1",
                   help="MOFid column name (default: mofid-v1).\n"
                        "MOFormer (2023) was trained on MOFid v1 (2019) and its vocab\n"
                        "was built from v1 strings, so do not use v2.")
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.source, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    if args.id_col not in cols:
        print(f"[STOP] column '{args.id_col}' not found. Some available columns: {cols[:12]}")
        return 2
    print(f"source {len(rows)} rows")

    if args.mofid_col not in cols:
        print(f"[STOP] column '{args.mofid_col}' not found.")
        print(f"       MOFid-related columns: {[c for c in cols if 'mofid' in c.lower()]}")
        return 2
    print(f"  MOFid column: {args.mofid_col}")

    with open(args.label_file, encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))
    lcols = list(lrows[0].keys())
    lab_col = args.label_col or next(c for c in lcols if c != args.label_id_col)
    labels = {r[args.label_id_col]: r[lab_col] for r in lrows}
    print(f"{len(labels)} labels  (column '{lab_col}')")

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    wanted = [m for k in ("train", "val", "test") for m in split[k]]
    print(f"split  train {len(split['train'])} / val {len(split['val'])} "
          f"/ test {len(split['test'])}  = {len(wanted)}")

    src = {r[args.id_col]: r for r in rows}
    mofid, reason, unknown_topo = {}, {}, set()
    for mid in wanted:
        r = src.get(mid)
        if r is None:
            reason[mid] = "not_in_source"
            continue
        got, why = to_moformer(r.get(args.mofid_col))
        if got:
            mofid[mid] = got
            if why == "ok_unknown_topology":
                unknown_topo.add(mid)
        else:
            reason[mid] = why

    print()
    print("=" * 64)
    print("MOFid coverage")
    print("=" * 64)
    print(f"  converted  {len(mofid)} / {len(wanted)}  "
          f"({100*len(mofid)/len(wanted):.1f}%)")
    if unknown_topo:
        print(f"      topology known     {len(mofid)-len(unknown_topo)}")
        print(f"      topology unknown   {len(unknown_topo)}  "
              f"(mapped to the UNKNOWN / ERROR tokens of the MOFormer vocab)")
    if reason:
        print(f"  failed     {len(reason)}")
        for k, v in Counter(reason.values()).most_common():
            print(f"      {k:20s} {v}")
        print()
        print("  failed structures (up to 10)")
        for m in list(reason)[:10]:
            print(f"      {m}   {reason[m]}")

    print()
    print(f"  {'split':6s} {'total':>7s} {'usable':>7s} {'lost':>7s}")
    for k in ("train", "val", "test"):
        tot = len(split[k])
        ok = sum(1 for m in split[k] if m in mofid)
        print(f"  {k:6s} {tot:7d} {ok:7d} {tot-ok:7d}")

    if reason:
        print()
        print("=" * 64)
        print("A decision is needed")
        print("=" * 64)
        print("  How should structures without a MOFid be handled?")
        print()
        print("  (a) Exclude them")
        print("      -> MOFormer alone uses a different test set; direct comparison breaks.")
        print("         The paper must state 'MOFormer was evaluated on the N structures for")
        print("         which a MOFid could be parsed'.")
        print()
        print("  (b) Re-evaluate CMoNet without the same structures")
        print("      -> Fair comparison, but CMoNet results must be recomputed.")
        print("         Dropping those rows from test_predictions.csv and recomputing")
        print("         the metrics is enough; no retraining is needed.")
        print()
        print("  (c) Regenerate the MOFids")
        print("      -> Re-extract from the CIFs with the mofid package. Time-consuming.")
        print()
        print("  Recommended: (b). Both models are compared on the same subset.")
        if args.strict:
            print()
            print("[STOP] aborting because of --strict")
            return 2

    no_label = [m for m in mofid if m not in labels]
    if no_label:
        print(f"\n[STOP] {len(no_label)} structures without a label: {no_label[:5]}")
        return 2

    for k in ("train", "val", "test"):
        ids = [m for m in split[k] if m in mofid]
        with open(out / f"{k}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for m in ids:
                w.writerow([mofid[m], labels[m]])
        print(f"\nsaved  {out}/{k}.csv   {len(ids)} rows")

    with open(out / "id_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "row", "coreid"])
        for k in ("train", "val", "test"):
            for i, m in enumerate([x for x in split[k] if x in mofid]):
                w.writerow([k, i, m])
    print(f"saved  {out}/id_map.csv   (row index -> coreid, for group metrics)")

    print()
    print("conversion examples")
    for m in list(mofid)[:3]:
        s = mofid[m]
        print(f"  {m}")
        print(f"    {s[:100]}{'...' if len(s) > 100 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
