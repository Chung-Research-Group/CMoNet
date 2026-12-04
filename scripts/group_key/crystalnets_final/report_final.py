"""Report for the final groups (reads _final_keys.pkl from make_final_groups.py)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import pandas as pd
H = legacy('crystalnets/final')
B = Path(str(legacy('cv5_work')))
k = pd.read_pickle(H / "_final_keys.pkl")
g = k.group_id_final
sz = k.groupby("group_id_final").size()
lab = k.groupby("group_id_final").KH_Label_binary.nunique()
print(f"[1] final groups {g.nunique()}  (size>1: {(sz>1).sum()}, structures in size>1: {sz[sz>1].sum()})  max size {sz.max()}  "
      f"mixed-label groups {(lab>1).sum()} (structures {sz[lab>1].sum()})  [old: {k.groupby('group_id_old').KH_Label_binary.nunique().gt(1).sum()}]")
big = sz.sort_values(ascending=False).head(5)
for gi, n in big.items():
    x = k[k.group_id_final == gi]
    print(f"    group {gi}: {n} str, old groups {x.group_id_old.nunique()}, metal {x.metal.iloc[0]}, topo {x.topology_sn.iloc[0][:40]}, labels {x.KH_Label_binary.value_counts().to_dict()}")
ct = pd.crosstab(k.group_id_final, k.group_id_old) > 0
opn, npo = ct.sum(axis=1), ct.sum(axis=0)
merged, split = opn[opn > 1], npo[npo > 1]
print(f"[2] new groups merging >1 old group: {len(merged)} (old groups involved {merged.sum()}, structures {sz[merged.index].sum()})")
print(f"    old groups split: {len(split)} (structures {k.group_id_old.isin(split.index).sum()}; into {split.sum()} pieces)")
kinds = k[k.group_id_final.isin(merged.index)].groupby("group_id_final").key_coverage_old.apply(lambda s: "+".join(sorted(set(s))))
print("    merged groups by old statuses:", kinds.value_counts().to_dict())
# reason of each split: compare key fields among pieces
rows = []
for og in split.index:
    x = k[k.group_id_old == og]
    pieces = x.groupby("group_id_final")
    reason = []
    if x.metal.nunique() > 1: reason.append("metal")
    if x.topology_sn.nunique() > 1: reason.append("topology")
    l1 = x.key_v1.str.split("|").str[1]; l2 = x.key_v2.str.split("|").str[1]
    if not reason: reason.append("linker/other")
    tops = " / ".join(f"{len(y)}x {y.topology_sn.iloc[0][:48]}" for _, y in sorted(pieces, key=lambda t: -len(t[1])))
    nsub = " / ".join(",".join(map(str, sorted(set(y.n_subnets_sn)))) for _, y in sorted(pieces, key=lambda t: -len(t[1])))
    rows.append(dict(old_group=og, n=len(x), pieces=x.group_id_final.nunique(), reason="+".join(reason), old_status=x.key_coverage_old.iloc[0],
                     metal=x.metal.iloc[0], pieces_topology=tops, pieces_n_subnets=nsub, example=x.index[0]))
sp = pd.DataFrame(rows).sort_values(["n"], ascending=False)
sp.to_csv(H / "split_old_groups.csv", index=False)
print("    split reasons:", sp.reason.value_counts().to_dict())
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(sp.head(10)[["old_group", "n", "metal", "pieces_topology", "pieces_n_subnets", "example"]].to_string(index=False))
# [3] dupcheck pairs
mp = pd.read_csv(B / "dupcheck/matched_pairs.csv")
cross = mp[~mp.same_group]
same = cross.coreid_a.map(g).values == cross.coreid_b.map(g).values
print(f"[3] dupcheck different-old-group pairs now same group: {same.sum()}/{len(cross)}; all matched pairs same {(mp.coreid_a.map(g).values==mp.coreid_b.map(g).values).sum()}/{len(mp)}")
why = []
for x, y in zip(cross.coreid_a[~same], cross.coreid_b[~same]):
    A, Bq = k.loc[x], k.loc[y]
    r = []
    if A.metal != Bq.metal: r.append("metal")
    if A.topology_sn != Bq.topology_sn: r.append("topology")
    if A.has_mofid and Bq.has_mofid:
        la = {A.key_v1.split("|")[1] if A.key_v1 else None, ("2", A.key_v2.split("|")[1]) if A.key_v2 else None} - {None}
        lb = {Bq.key_v1.split("|")[1] if Bq.key_v1 else None, ("2", Bq.key_v2.split("|")[1]) if Bq.key_v2 else None} - {None}
        if not (la & lb): r.append("linker")
        kind = "both MOFid"
    else:
        if A.reduced_formula != Bq.reduced_formula: r.append("formula")
        kind = "MOFid-less involved"
    why.append(f"{kind}: " + ("+".join(r) or "?"))
print("    remaining pairs by cause:", pd.Series(why).value_counts().to_dict())
# [4] metal cross-check
drop = json.load(open(H / "mofid_drop_counts.json"))
print(f"[4] metal cross-check drops: v1 {drop['v1_metal']} v2 {drop['v2_metal']}; refcode drops: v1 {drop['v1_refcode']} v2 {drop['v2_refcode']}")
nm = k[~k.has_mofid]
print(f"    MOFid-less structures {len(nm)} (old no_MOFid {int((nm.key_coverage_old=='no_MOFid').sum())}, other {int((nm.key_coverage_old!='no_MOFid').sum())}); "
      f"in size>1 groups {(nm.group_id_final.map(sz)>1).sum()}; groups with MOFid-less + MOFid structures "
      f"{k.groupby('group_id_final').has_mofid.agg(lambda s: s.any() and (~s).any()).sum()}; MOFid structures linked by formula {int(k.formula_link.sum())}")
# [5] leakage in existing splits
rows = []
splits = {f"cv5 fold{i}": B / f"cv5/splits/split_fold{i}.json" for i in range(5)}
splits["orig split.json"] = B / "MEFNet_classifier/2_MEFNet_training/data/splits/split.json"
for name, p in splits.items():
    s = json.loads(p.read_text())
    gtr, gva = set(g[s["train"]]), set(g[s["val"]])
    te = pd.Index(s["test"])
    tr = g[te].isin(gtr); va = g[te].isin(gva)
    rows.append(dict(split=name, n_test=len(te), test_group_in_train=int(tr.sum()), test_group_in_val=int(va.sum()),
                     test_group_in_train_or_val=int((tr | va).sum()), frac=round((tr | va).mean(), 4),
                     val_group_in_train=int(g[s["val"]].isin(gtr).sum())))
lk = pd.DataFrame(rows); lk.to_csv(H / "leakage_old_splits.csv", index=False)
print("[5] leakage of existing splits under final groups:"); print(lk.to_string(index=False))
c = lk[lk.split.str.startswith("cv5")]
print(f"    cv5 total: {c.test_group_in_train_or_val.sum()}/{c.n_test.sum()} = {c.test_group_in_train_or_val.sum()/c.n_test.sum():.4f}")
