#!/usr/bin/env python
"""Independent check of the 5-fold group splits (does not reuse any cv5 code).

Usage:
  python verify_cv_independent.py --assign data/splits/split_assignment.csv \
      --folds cv5/splits --orig data/splits/split.json

Checks (all order-independent unless marked):
  1. Each fold: train/val/test are disjoint and together cover all structures.
  2. No group_id appears in two sets of the same fold.
  3. The five test folds cover every structure exactly once.
  4. Structure-level hydrophilic ratio of every set and set sizes.
  5. (order-dependent) Re-running StratifiedGroupKFold reproduces the original
     split.json and the five folds. A mismatch here alone is a warning, not a
     failure, because it depends on row order and the scikit-learn version.
Exit code 0 = all hard checks pass, 1 = at least one hard check failed.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd


def load_split(path):
    d = json.load(open(path))
    return {k: set(map(str, d[k])) for k in ("train", "val", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", required=True, help="split_assignment.csv (coreid, group_id, KH_Label_binary)")
    ap.add_argument("--folds", required=True, help="folder with split_fold{0..4}.json")
    ap.add_argument("--orig", default=None, help="original split.json (optional, for reproduction check)")
    ap.add_argument("--label_col", default="KH_Label_binary")
    a = ap.parse_args()

    df = pd.read_csv(a.assign)
    df["coreid"] = df["coreid"].astype(str)
    if df["coreid"].duplicated().any():
        sys.exit("FAIL: duplicated coreid in assignment file")
    ids = set(df["coreid"])
    grp = dict(zip(df["coreid"], df["group_id"]))
    lab = dict(zip(df["coreid"], df[a.label_col].astype(int)))
    total_ratio = np.mean(list(lab.values()))
    print(f"structures={len(ids)} groups={df['group_id'].nunique()} hydrophilic={100*total_ratio:.2f}%")

    files = sorted(glob.glob(os.path.join(a.folds, "split_fold*.json")))
    if len(files) != 5:
        sys.exit(f"FAIL: expected 5 fold files, found {len(files)}")

    fails = []
    test_count = {}
    print(f"\n{'fold':<6}{'set':<7}{'n':>6}{'share%':>8}{'hydrophilic%':>14}")
    for f in files:
        k = os.path.basename(f)
        s = load_split(f)
        unknown = set().union(*s.values()) - ids
        if unknown:
            fails.append(f"{k}: {len(unknown)} ids not in assignment file")
        for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
            if s[x] & s[y]:
                fails.append(f"{k}: {x}/{y} share {len(s[x] & s[y])} structures")
            gx = {grp[i] for i in s[x] if i in grp}
            gy = {grp[i] for i in s[y] if i in grp}
            if gx & gy:
                fails.append(f"{k}: {x}/{y} share {len(gx & gy)} groups (leakage)")
        if set().union(*s.values()) != ids:
            fails.append(f"{k}: sets do not cover all structures")
        for name in ("train", "val", "test"):
            r = np.mean([lab[i] for i in s[name]])
            print(f"{k[-6]:<6}{name:<7}{len(s[name]):>6}{100*len(s[name])/len(ids):>8.1f}{100*r:>14.2f}")
        for i in s["test"]:
            test_count[i] = test_count.get(i, 0) + 1

    missing = ids - set(test_count)
    multi = [i for i, c in test_count.items() if c > 1]
    if missing or multi:
        fails.append(f"test folds: {len(missing)} never tested, {len(multi)} tested more than once")
    else:
        print("\ntest folds cover every structure exactly once")

    # order-dependent reproduction (warning only)
    try:
        import sklearn
        from sklearn.model_selection import StratifiedGroupKFold
        y = df[a.label_col].astype(int).values
        g = df["group_id"].values
        cid = df["coreid"].values
        print(f"\nscikit-learn {sklearn.__version__} reproduction check (row order of the assignment file):")
        if a.orig:
            parts = [cid[t] for _, t in StratifiedGroupKFold(10, shuffle=True, random_state=42).split(cid, y, g)]
            rep = {"train": set(np.concatenate(parts[:8])), "val": set(parts[8]), "test": set(parts[9])}
            o = load_split(a.orig)
            print("  original split.json:", "reproduced" if rep == o else "NOT reproduced (warning)")
        ok = True
        outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(cid, y, g))
        for k, (tr, te) in enumerate(outer):
            inner = next(StratifiedGroupKFold(8, shuffle=True, random_state=42).split(cid[tr], y[tr], g[tr]))
            rep = {"train": set(cid[tr][inner[0]]), "val": set(cid[tr][inner[1]]), "test": set(cid[te])}
            f = os.path.join(a.folds, f"split_fold{k}.json")
            if os.path.exists(f) and rep != load_split(f):
                ok = False
        print("  5 folds:", "reproduced" if ok else "NOT reproduced (warning)")
    except Exception as e:
        print(f"\nreproduction check skipped: {e}")

    if fails:
        print("\nFAIL")
        for x in fails:
            print("  -", x)
        sys.exit(1)
    print("\nPASS: all hard checks")


if __name__ == "__main__":
    main()
