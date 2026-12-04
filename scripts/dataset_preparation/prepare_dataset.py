"""Filter the CoRE MOF 2024 ASR water dataset (CR checkers, unlabeled, OMS) and write labels.

Outputs intermediate CSVs, id_prop label files, filter_log.txt and filter_summary.csv."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        if _s is not None and (_s.encoding or "").lower().replace("-", "") != "utf8":
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


ID_COL = "coreid"
LABEL_COL = "KH_Classes"

CHECKER_FILE = "CoREMOF_v8.csv"

CLSCORE_MIN = 0.5

MOSAEC_FLAGS = ["impossible", "unknown", "zero_valence", "noint_flag",
                "low_prob_1", "low_prob_2", "low_prob_3", "low_prob_multi"]

MOFCHECKER_FALSE = ["has_atomic_overlaps", "has_overcoordinated_c",
                    "has_overcoordinated_n", "has_overcoordinated_h",
                    "has_suspicious_terminal_oxo", "has_undercoordinated_c",
                    "has_undercoordinated_n", "has_lone_molecule",
                    "has_high_charges"]
MOFCHECKER_TRUE = ["has_metal", "has_carbon", "is_porous"]

CHEN_MANZ_FALSE = ["overlapping", "under_carbon", "over_carbon", "isolated"]

UNLABELED = ["none", "unknown", "KH_1", "eq_none"]

CLASS_MAP_QUATERNARY = {
    "superstrong": 3, "superstrong_high_loading": 3,
    "strong": 2, "strong_high_loading": 2,
    "weak": 1, "weak_KH": 1,
    "superweak": 0,
}
CLASS_MAP_BINARY = {
    "superstrong": 1, "superstrong_high_loading": 1,
    "strong": 1, "strong_high_loading": 1,
    "weak": 0, "weak_KH": 0,
    "superweak": 0,
}

EXPORT_COLS = [ID_COL, "KH_Label", "mofid-v1", "mofid-v2", "LCD", "PLD",
               "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)"]

OMS_BOOL_MAP = {"yes": True, "no": False, "true": True, "false": False,
                "1": True, "0": False, "y": True, "n": False}


def _require(df: pd.DataFrame, cols: list[str], where: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"[{where}] missing columns: {missing}\n  actual columns: {list(df.columns)}")


def _read_checker(root: Path, name: str) -> pd.DataFrame:
    p = root / name / CHECKER_FILE
    if not p.is_file():
        raise FileNotFoundError(f"checker result not found: {p}")
    df = pd.read_csv(p)
    _require(df, ["id"], name)
    return df


def check_mofclassifier(root: Path, clscore_min: float) -> tuple[set, set]:
    df = _read_checker(root, "MOFClassifier")
    _require(df, ["CLscore"], "MOFClassifier")
    return set(df["id"]), set(df.loc[df["CLscore"] >= clscore_min, "id"])


def check_mosaec(root: Path) -> tuple[set, set]:
    df = _read_checker(root, "MOSAEC")
    _require(df, MOSAEC_FLAGS, "MOSAEC")
    return set(df["id"]), set(df.loc[~df[MOSAEC_FLAGS].astype(bool).any(axis=1), "id"])


def check_mofchecker(root: Path) -> tuple[set, set]:
    df = _read_checker(root, "MOFChecker")
    _require(df, MOFCHECKER_FALSE + MOFCHECKER_TRUE, "MOFChecker")
    cond = (~df[MOFCHECKER_FALSE].astype(bool).any(axis=1)) & \
           (df[MOFCHECKER_TRUE].astype(bool).all(axis=1))
    return set(df["id"]), set(df.loc[cond, "id"])


def check_chen_manz(root: Path) -> tuple[set, set]:
    df = _read_checker(root, "Chen-Manz")
    _require(df, CHEN_MANZ_FALSE, "Chen-Manz")
    return set(df["id"]), set(df.loc[~df[CHEN_MANZ_FALSE].astype(bool).any(axis=1), "id"])


CHECKERS = {
    "MOFClassifier": check_mofclassifier,
    "MOSAEC":        check_mosaec,
    "MOFChecker":    check_mofchecker,
    "Chen-Manz":     check_chen_manz,
}


def detect_oms_column(df: pd.DataFrame, override: str | None = None) -> str:
    if override:
        _require(df, [override], "OMS")
        return override

    def norm(c: str) -> str:
        return re.sub(r"[\s_\-]+", "", c).lower()

    KNOWN = {"hasoms", "hasopenmetalsite", "hasopenmetalsites",
             "openmetalsite", "openmetalsites", "oms"}
    exact = [c for c in df.columns if norm(c) in KNOWN]
    if len(exact) == 1:
        return exact[0]

    tok = [c for c in df.columns
           if re.search(r"(?<![A-Za-z])OMS(?![A-Za-z])", c, re.IGNORECASE)
           or re.search(r"open[\s_\-]*metal", c, re.IGNORECASE)]
    cand = exact or tok
    if not cand:
        raise KeyError("OMS column not found. Specify it with --oms-col.\n"
                       f"  actual columns: {list(df.columns)}")

    boolean = []
    for c in cand:
        vals = df[c].astype(str).str.strip().str.lower().dropna().unique()
        if len(vals) and all(v in OMS_BOOL_MAP for v in vals):
            boolean.append(c)

    if len(boolean) == 1:
        return boolean[0]
    if len(boolean) > 1:
        raise KeyError(f"Multiple OMS column candidates: {boolean}. Specify one with --oms-col.")
    raise KeyError(
        f"None of the OMS column candidates {cand} holds Yes/No values.\n"
        f"  example values per candidate: "
        + "; ".join(f"{c}={list(df[c].astype(str).unique()[:4])}" for c in cand)
        + "\n  Specify the column with --oms-col.")


def oms_to_bool(s: pd.Series) -> pd.Series:
    flag = s.astype(str).str.strip().str.lower().map(OMS_BOOL_MAP)
    bad = s[flag.isna()].unique()
    if len(bad):
        raise ValueError(f"unparsable OMS values: {bad[:10]}")
    return flag.astype(bool)


def report_oms_confounding(df: pd.DataFrame, oms_flag: pd.Series) -> pd.DataFrame:
    ct = pd.crosstab(df[LABEL_COL], oms_flag.rename("hasOMS"))
    ct = ct.rename(columns={False: "OMS_No", True: "OMS_Yes"})
    for c in ("OMS_No", "OMS_Yes"):
        if c not in ct:
            ct[c] = 0
    ct["total"] = ct["OMS_No"] + ct["OMS_Yes"]
    ct["OMS_ratio_%"] = (100 * ct["OMS_Yes"] / ct["total"]).round(1)
    return ct.sort_values("OMS_ratio_%", ascending=False)


class Tee:
    """Print to screen and keep lines for the log file."""
    def __init__(self, path: Path):
        self.lines: list[str] = []
        self.path = path

    def __call__(self, *args) -> None:
        s = " ".join(str(a) for a in args)
        print(s)
        self.lines.append(s)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["KH_Label_quaternary"] = d[LABEL_COL].map(CLASS_MAP_QUATERNARY).astype("Int64")
    d["KH_Label_binary"] = d[LABEL_COL].map(CLASS_MAP_BINARY).astype("Int64")
    return d


def copy_structures(ids, src: Path, dst: Path, move: bool) -> tuple[int, int]:
    dst.mkdir(parents=True, exist_ok=True)
    op = shutil.move if move else shutil.copy2
    ok = miss = 0
    for cid in map(str, ids):
        s = src / f"{cid}.cif"
        if s.is_file():
            op(str(s), str(dst / f"{cid}.cif")); ok += 1
        else:
            miss += 1
    return ok, miss


def run(args) -> int:
    """Run the four filtering stages and write all outputs."""
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log = Tee(outdir / "filter_log.txt")
    summary_rows: list[dict] = []

    base = Path(args.base)
    df0 = pd.read_csv(base)
    _require(df0, [ID_COL, LABEL_COL], "base")
    n0 = len(df0)
    ids0 = set(df0[ID_COL])

    log("=" * 72)
    log(f"input : {base}")
    log(f"structures : {n0}    columns : {df0.shape[1]}")
    log("=" * 72)
    ndup = int(df0[ID_COL].duplicated().sum())
    log(f"  {ID_COL} duplicated : {ndup}" + ("   <-- split leakage risk" if ndup else ""))
    n_nan = int(df0[LABEL_COL].isna().sum())
    log(f"  {LABEL_COL} NaN : {n_nan}"
        + ("   <-- not removed in Stage 2 (dropped in Stage 4)" if n_nan else ""))

    log("\n" + "=" * 72)
    log("Stage 1  remove error MOFs - per checker")
    log("=" * 72)

    ev: dict[str, set] = {}
    ps: dict[str, set] = {}
    for name, fn in CHECKERS.items():
        e, p = fn(Path(args.checker_root), args.clscore_min) \
            if name == "MOFClassifier" else fn(Path(args.checker_root))
        ev[name], ps[name] = e, p

    log(f"  {'checker':15s} {'eval':>7s} {'noeval':>7s} {'fail':>7s} {'pass':>7s} "
        f"{'removed':>7s} {'unique':>8s}")
    log("  " + "-" * 63)
    for name in CHECKERS:
        evaluated = ids0 & ev[name]
        passed = ids0 & ps[name]
        not_eval = len(ids0 - ev[name])
        failed = len(evaluated - passed)
        removed = len(ids0 - passed)
        others = ids0.copy()
        for o in CHECKERS:
            if o != name:
                others &= ps[o]
        unique = len(others - passed)
        log(f"  {name:15s} {len(evaluated):7d} {not_eval:7d} {failed:7d} "
            f"{len(passed):7d} {removed:7d} {unique:8d}")
        summary_rows.append(dict(stage="Stage1", item=name, evaluated=len(evaluated),
                                 not_evaluated=not_eval, failed=failed,
                                 passed=len(passed), removed=removed,
                                 unique_removed=unique))

    passing = ids0.copy()
    for p in ps.values():
        passing &= p
    all_evaluated = ids0.copy()
    for e in ev.values():
        all_evaluated &= e

    log("  " + "-" * 63)
    log(f"  passed all 4 (intersection)  : {len(passing)}")
    log(f"  evaluated by all 4 checkers  : {len(all_evaluated)}")
    lost = len(ids0) - len(all_evaluated)
    log(f"  lost because not evaluated  : {lost}"
        + ("   <-- 'not evaluated', not 'failed'; check the cause" if lost else ""))

    m_err = df0[ID_COL].isin(passing)
    if int(m_err.sum()) == 0:
        log("\n  [STOP] no checker id matches any coreid in the base file.")
        log(f"         base example : {df0[ID_COL].iloc[0]!r}")
        log.save()
        return 2
    df1 = df0[m_err].copy()
    log(f"\n  Stage 1 : {n0} - {n0 - len(df1)} = {len(df1)}")

    log("\n" + "=" * 72)
    log("Stage 2  remove unlabeled - per category")
    log("=" * 72)
    log(f"  {'KH_Classes':22s} {'count':>8s}")
    log("  " + "-" * 31)
    removed2 = 0
    for cat in UNLABELED:
        n = int((df1[LABEL_COL] == cat).sum())
        removed2 += n
        log(f"  {cat:22s} {n:8d}")
        summary_rows.append(dict(stage="Stage2", item=cat, removed=n))
    log("  " + "-" * 31)
    log(f"  {'removed subtotal':22s} {removed2:8d}")
    log(f"  {'(NaN, not removed)':22s} {int(df1[LABEL_COL].isna().sum()):8d}")

    df2 = df1[~df1[LABEL_COL].isin(UNLABELED)].copy()
    assert len(df1) - len(df2) == removed2, "Stage2 removal count mismatch"
    log(f"\n  Stage 2 : {len(df1)} - {removed2} = {len(df2)}")

    log("\n  remaining label distribution:")
    for cat, n in df2[LABEL_COL].value_counts().items():
        log(f"    {str(cat):26s} {n:7d}")

    log("\n" + "=" * 72)
    log("Stage 3  remove OMS")
    log("=" * 72)
    oms_col = detect_oms_column(df2, args.oms_col)
    oms_flag = oms_to_bool(df2[oms_col])
    n_oms = int(oms_flag.sum())
    log(f"  column used         : {oms_col}")
    log(f"  with OMS (removed)  : {n_oms}")
    log(f"  without OMS (kept)  : {int((~oms_flag).sum())}")
    df3 = df2[~oms_flag].copy()
    assert len(df2) - len(df3) == n_oms, "Stage3 removal count mismatch"
    log(f"\n  Stage 3 : {len(df2)} - {n_oms} = {len(df3)}")
    summary_rows.append(dict(stage="Stage3", item="hasOMS==Yes", removed=n_oms))

    log("\n" + "=" * 72)
    log("Summary by stage")
    log("=" * 72)
    log(f"  {'stage':20s} {'removed':>8s} {'kept':>8s} {'of input':>9s}")
    log("  " + "-" * 48)
    stages = [("input", 0, n0), ("Stage1 error", n0 - len(df1), len(df1)),
              ("Stage2 unlabeled", len(df1) - len(df2), len(df2)),
              ("Stage3 OMS", len(df2) - len(df3), len(df3))]
    for nm, rm, rem in stages:
        log(f"  {nm:20s} {rm:8d} {rem:8d} {100*rem/n0:8.2f}%")
        summary_rows.append(dict(stage="cascade", item=nm, removed=rm, remaining=rem))

    s0, s1 = ids0, set(df1[ID_COL])
    s2, s3 = set(df2[ID_COL]), set(df3[ID_COL])
    assert s3 <= s2 <= s1 <= s0, "stage subset relation violated"
    assert not oms_to_bool(df3[oms_col]).any(), "OMS structures remain in df3"
    log("\n  [check] df3 ⊆ df2 ⊆ df1 ⊆ df0, no OMS in df3")

    log("\n" + "=" * 72)
    log("Intermediate files - all columns + 2 label columns")
    log("=" * 72)
    out1 = df1
    out2 = add_label_columns(df2)
    out3 = add_label_columns(df3)
    for d, fn, note in [(out1, "ASR_data_without_error.csv", "Stage1"),
                        (out2, "ASR_data_without_error_unlabeled.csv",
                         "Stage1+2  = withOMS"),
                        (out3, "ASR_data_without_error_unlabeled_OMS.csv",
                         "Stage1+2+3 = noOMS")]:
        d.to_csv(outdir / fn, index=False)
        log(f"  {fn:46s} {len(d):6d} rows x {d.shape[1]:2d} cols   {note}")
    log("\n  label columns: KH_Label_quaternary, KH_Label_binary "
        "(added to Stage2/3 outputs only; Stage1 still contains unlabeled rows)")

    log("\n" + "=" * 72)
    log("Label confounding of OMS removal (Stage2)")
    log("=" * 72)
    log(report_oms_confounding(df2, oms_flag).to_string())
    log("\n  A large OMS-ratio difference between classes means OMS removal")
    log("    shifts the class distribution; train on both withOMS and noOMS to compare.")

    VARIANTS = {"withOMS": out2, "noOMS": out3}
    log("\n" + "=" * 72)
    log("Stage 4  training files - 2 variants x 2 label schemes")
    log("=" * 72)

    made = []
    for vname, vdf in VARIANTS.items():
        for sname in ("quaternary", "binary"):
            col = f"KH_Label_{sname}"
            lab = vdf[col]
            n_drop = int(lab.isna().sum())
            if n_drop:
                log(f"  [note] {vname}/{sname}: dropped {n_drop} unlabeled rows "
                    f"({LABEL_COL} is NaN)")
            keep = lab.notna()
            out = pd.DataFrame({ID_COL: vdf.loc[keep, ID_COL].values,
                                "KH_Label": lab[keep].astype(int).values})

            vc = out["KH_Label"].value_counts().sort_index()
            share = (100 * vc / vc.sum()).round(1)
            imb = vc.max() / max(vc.min(), 1)

            path = outdir / f"id_prop_{vname}_{sname}.csv"
            out.to_csv(path, index=False, header=not args.no_header)
            made.append(path)

            log(f"\n  {path.name}   ({len(out)} rows)")
            for k in vc.index:
                log(f"    label {k} : {vc[k]:7d}  ({share[k]:5.1f}%)")
            log(f"    max/min ratio {imb:.1f}"
                + ("   <-- severe imbalance, use macro-F1" if imb > 10 else ""))
            summary_rows.append(dict(stage="Stage4", item=path.name,
                                     remaining=len(out)))

    hdr = None if args.no_header else "infer"
    for vname in VARIANTS:
        a = pd.read_csv(outdir / f"id_prop_{vname}_quaternary.csv", header=hdr)
        b = pd.read_csv(outdir / f"id_prop_{vname}_binary.csv", header=hdr)
        assert len(a) == len(b), f"{vname}: quaternary/binary row count mismatch"
    an = pd.read_csv(outdir / "id_prop_noOMS_binary.csv", header=hdr)
    aw = pd.read_csv(outdir / "id_prop_withOMS_binary.csv", header=hdr)
    assert set(an.iloc[:, 0]) <= set(aw.iloc[:, 0]), "noOMS NOT subset of withOMS"
    log("\n  [check] row counts match per variant, noOMS ⊆ withOMS")

    if args.organize_cif:
        log("\n" + "=" * 72)
        log(f"Structures: {'move' if args.move else 'copy'}")
        log("=" * 72)
        src = Path(args.cif_src)
        if not src.is_dir():
            log(f"  [warn] source folder not found: {src} - skipped")
        elif args.move:
            log("  [STOP] --move cannot be used because both variants share the source files.")
            log.save()
            return 2
        else:
            for vname, vdf in VARIANTS.items():
                dst = outdir / f"dataset_{vname}"
                ok, miss = copy_structures(vdf[ID_COL], src, dst, False)
                log(f"  dataset_{vname:8s} : {ok:6d} copied, {miss} missing"
                    + ("   <-- check id spelling" if miss else ""))
                summary_rows.append(dict(stage="CIF", item=f"dataset_{vname}",
                                         remaining=ok, removed=miss))

    pd.DataFrame(summary_rows).to_csv(outdir / "filter_summary.csv", index=False)
    log("\n" + "=" * 72)
    log("Done")
    log("=" * 72)
    log(f"  log       : filter_log.txt")
    log(f"  summary   : filter_summary.csv")
    log(f"  interm.   : ASR_data_without_error*.csv (3 files)")
    log(f"  training  : {', '.join(p.name for p in made)}")
    log.save()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Prepare the CoRE MOF ASR dataset (builds withOMS and noOMS variants)")
    p.add_argument("--base", default="data/raw/ASR_data_20250124_internal.csv")
    p.add_argument("--checker-root", default="data/raw/benchmark4DBs")
    p.add_argument("--outdir", default="data/dataset")
    p.add_argument("--clscore-min", type=float, default=CLSCORE_MIN)
    p.add_argument("--oms-col", default=None, help="name of the OMS column (auto-detected if omitted)")
    p.add_argument("--no-header", action="store_true",
                   help="write id_prop files without a header (CGCNN convention)")
    p.add_argument("--organize-cif", action="store_true")
    p.add_argument("--cif-src", default="data/raw/ASR")
    p.add_argument("--move", action="store_true",
                   help="move instead of copy (not allowed when building both variants)")
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
