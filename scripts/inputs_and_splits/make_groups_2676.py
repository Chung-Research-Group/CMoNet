"""Final group rule (built from scratch, no training).
Keys, all 'metal | second | topology':
  metal    = sorted 'Metal Types' column
  topology = CrystalNets 1.2.0 SingleNodes, interpenetration dropped: '+'.join(sorted distinct subnet topologies),
             subnet topology = RCSR/DB name if named else 'genome(<canonical genome>)'
  v1 key: MOFid-v1 linker; v2 key: MOFid-v2 linker (linker = sorted '.'-join of SMILES components with no metal atom;
          metal set for the linker = keylib.METALS (Si, As not metals here, so Si-centred organic linkers stay linkers;
          this set reproduces the old 1967 groups); v2 SBU tokens like [C6O13Zn4_Type-1] read fully)
  formula key: reduced formula from the CIF (pymatgen; formula_features.py -> data/grouping/formula_features.csv)
MOFid version valid if: parseable, refcode check (the ';<name>' at the end of the MOFid string equals the dataset 'refcode'),
  metal cross-check (no metal of keylib.METALS+Si,As in the MOFid SMILES that is absent from Metal Types; MOFid missing a metal is kept), non-empty linker.
Linking: MOFid structures share a group if their v1 keys or v2 keys are equal.
  A structure without valid MOFid is linked to every structure (with or without MOFid) with the same formula key.
  MOFid structures are not compared with each other by formula key."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os, sys, json, re
sys.path.insert(0, str(legacy('revision/stageB_input/code')))
os.environ.setdefault("V2_FIX", "1")
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(legacy('MEFNet_package/code/1_grouping')))  # instruction 18 copy
import keylib
from keylib import load, parse, linker, elems
XMETALS = keylib.METALS | {"Si", "As"}  # metal cross-check only (Metal Types vocabulary)
PKG = legacy('MEFNet_package')
# usage: make_final_groups.py [out_dir]  (default data/grouping/rebuild; the paper file is data/splits/split_assignment_new.csv)
H = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / "data/grouping/rebuild"
H.mkdir(parents=True, exist_ok=True)
CNOUT = Path(os.environ.get("CN_OUT", PKG / "data/grouping/crystalnets_singlenodes"))
# instruction 18 copy (stage B): 2,676 structures = paper non-OMS 2,611 (legacy row order) + the 65 added (sorted by coreid).
# The 2 structures removed in v3 stay in, so that the paper groups of the 2,609 common structures are formed exactly as
# in the paper (union-find links through them are kept); they are dropped from the split afterwards.
# Added rows: dataset row from the v3 bundle table, metal_types = sorted 'Metal Types', label from the bundle, no old group.
# CrystalNets / formula of the 65 from stageB_input/grouping_cn. ONLY_PAPER=1 keeps the 2,611 (check run).
_S = legacy('revision/stageB_input'); _B = _S / "mefnet_v3_stageB_20261125"
a, d = load()
if os.environ.get("ONLY_PAPER") != "1":
    _d3 = pd.read_csv(_B / "dataset/ASR_data_without_error_unlabeled_OMS.csv").set_index("coreid")
    _lab = pd.read_csv(_B / "dataset/id_prop_noOMS_binary.csv").set_index("coreid").KH_Label
    _o = sorted(set(_d3.index) - set(a.index)); assert len(_o) == 65
    a = pd.concat([a, pd.DataFrame({"group_id": pd.NA, "split": pd.NA, "key_coverage": pd.NA,
                                     "metal_types": [",".join(sorted(_d3.at[c, "Metal Types"].split(","))) for c in _o],
                                     "KH_Label_binary": _lab.loc[_o].values}, index=pd.Index(_o, name="coreid"))])
    d = pd.concat([d, _d3.loc[_o, d.columns]])
    _cn = sorted((_S / "grouping_cn/cn_65").glob("out_*.tsv")); _ff = [_S / "grouping_cn/formula_features_65.csv"]
else:
    _cn, _ff = [], []
d = d.loc[a.index]
sn = pd.concat([pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
                for f in sorted(CNOUT.glob("out_*.tsv")) + _cn]).set_index("coreid").loc[a.index]
assert (sn.exception == "").all() and set(";".join(sn.status).split(";")) <= {"named", "unnamed"}
def topo(r):
    t = [n if s == "named" else f"genome({g})" for s, n, g in zip(r.status.split(";"), r["name"].split(";"), r.genome.split(";"))]
    return "+".join(sorted(set(t)))
sn["topo"] = sn.apply(topo, axis=1)
feat = pd.concat([pd.read_csv(os.environ.get("FORMULA_CSV", PKG / "data/grouping/formula_features.csv"))] +
                 [pd.read_csv(f) for f in _ff]).set_index("coreid")
assert feat.index.is_unique
assert feat.error.isna().all()

rec, drop = [], {f"{v}_{k}": 0 for v in ("v1", "v2") for k in ("absent", "unparsed", "refcode", "metal", "empty_linker")}
for c, r in d.iterrows():
    metal = ",".join(sorted(r["Metal Types"].split(",")))
    C = set(r["Metal Types"].split(","))
    t = sn.topo[c]
    keys = {}
    for v, col in (("v1", "mofid-v1"), ("v2", "mofid-v2")):
        s = r[col]
        if not isinstance(s, str) or f" MOFid-{v}." not in s:
            drop[f"{v}_absent"] += 1; continue
        p = parse(s, v)
        if p is None:
            drop[f"{v}_unparsed"] += 1; continue
        if p[3] != r.refcode:
            drop[f"{v}_refcode"] += 1; continue
        M = set().union(*[elems(x, v) & XMETALS for x in p[0]])
        if M - C:
            drop[f"{v}_metal"] += 1; continue
        l = linker(p[0], v, "metal_only")
        if not l:
            drop[f"{v}_empty_linker"] += 1; continue
        keys[v] = f"{metal}|{l}|{t}"
    rec.append(dict(coreid=c, key_v1=keys.get("v1", ""), key_v2=keys.get("v2", ""),
                    key_formula=f"{metal}|{feat.reduced_formula[c]}|{t}", metal=metal, topology_sn=t,
                    reduced_formula=feat.reduced_formula[c], n_subnets_sn=int(sn.n_subnets[c]),
                    has_mofid=bool(keys), mofid_raw_present=isinstance(r["mofid-v1"], str) and " MOFid-v1." in r["mofid-v1"]
                                                         or isinstance(r["mofid-v2"], str) and " MOFid-v2." in r["mofid-v2"]))
k = pd.DataFrame(rec).set_index("coreid")
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
F = set(k.key_formula[~k.has_mofid])
k["formula_link"] = False
for c, r in k.iterrows():
    f(c)
    if r.key_v1: par[f(c)] = f("V1:" + r.key_v1)
    if r.key_v2: par[f(c)] = f("V2:" + r.key_v2)
    if r.key_formula in F:
        par[f(c)] = f("F:" + r.key_formula)
        if r.has_mofid: k.at[c, "formula_link"] = True
root = pd.Series({c: f(c) for c in k.index})
gid = {x: i for i, x in enumerate(dict.fromkeys(root))}
k["group_id_final"] = root.map(gid)
def cov(r):
    if not r.has_mofid: return "formula"
    s = "+".join(v for v in ("v1", "v2") if r[f"key_{v}"])
    return s + ("+formula" if r.formula_link else "")
k["key_coverage"] = k.apply(cov, axis=1)
k["group_id_old"] = a.group_id; k["key_coverage_old"] = a.key_coverage; k["KH_Label_binary"] = a.KH_Label_binary
k["metal_types"] = a.metal_types

k.reset_index()[["coreid", "group_id_old", "group_id_final", "key_v1", "key_v2", "key_formula", "KH_Label_binary",
                 "key_coverage", "key_coverage_old", "topology_sn", "n_subnets_sn", "reduced_formula"]].to_csv(H / "split_assignment_final.csv", index=False)
new = k.reset_index().rename(columns={"group_id_final": "group_id"})[
    ["coreid", "group_id", "key_coverage", "metal_types", "KH_Label_binary", "key_v1", "key_v2", "key_formula", "topology_sn", "reduced_formula"]]
new.to_csv(H / "split_assignment_new.csv", index=False)
json.dump(drop, open(H / "mofid_drop_counts.json", "w"), indent=1)
print("MOFid drop counts per version:", drop)
print("structures with valid MOFid", int(k.has_mofid.sum()), "; without", int((~k.has_mofid).sum()),
      "(of which raw MOFid string present but all versions dropped:", int((~k.has_mofid & k.mofid_raw_present).sum()), ")")
print("key_coverage:", k.key_coverage.value_counts().to_dict())
