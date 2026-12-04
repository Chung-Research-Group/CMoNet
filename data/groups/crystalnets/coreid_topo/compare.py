"""coreid topology token (2nd [...] in coreid) vs mofid-v1 / mofid-v2 topology and CrystalNets 1.2.0 SingleNodes / AllNodes.
match = token is one of the source's names (lowercase; MOFid comma lists, CN names over all subnets and comma alternatives).
MOFid strings parsed as-is (no refcode check). Values unknown/ERROR/NA/TODO and unnamed CN nets count as 'no name'."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import re, sys, os
sys.path.insert(0, str(legacy('crystalnets/regroup')))
from pathlib import Path
import pandas as pd
from keylib import load, parse, BAD
H = legacy('crystalnets/coreid_topo')
a, d = load()
def cn(dirname):
    o = pd.concat([pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
                   for f in sorted((H.parent / dirname).glob("out_*.tsv"))]).set_index("coreid").loc[a.index]
    assert (o.exception == "").all()
    return o.apply(lambda r: {x.strip().lower() for s, n in zip(r.status.split(";"), r["name"].split(";")) if s == "named"
                              for x in n.split(",")}, axis=1)
def mof(col, v):
    def f(s):
        p = parse(s, v)
        return set() if p is None else {x.lower() for x in p[1] if x.lower() not in BAD}
    return d[col].map(f)
src = {"mofid-v1": mof("mofid-v1", "v1"), "mofid-v2": mof("mofid-v2", "v2"),
       "CN SingleNodes": cn("full_single"), "CN AllNodes": cn("full")}
tok = pd.Series([re.match(r"\d{4}\[[^\]]*\]\[([^\]]*)\]", c).group(1).lower() for c in a.index], index=a.index)
has = tok != "nan"
print(f"coreid token: named {has.sum()}, [nan] {(~has).sum()} of {len(tok)}")
rows = []
res = pd.DataFrame({"coreid": a.index, "coreid_topo": tok.values, "key_coverage": a.key_coverage.values})
for name, s in src.items():
    m = pd.Series([t in x for t, x in zip(tok, s)], index=a.index)
    named = s.map(len) > 0
    exact = pd.Series([x == {t} for t, x in zip(tok, s)], index=a.index)
    res[name] = s.map(lambda x: ",".join(sorted(x))).values; res[name + "_match"] = m.values
    rows.append({"source": name,
                 "match / named-token": f"{m[has].sum()}/{has.sum()} = {m[has].mean():.3f}",
                 "only-name match": f"{exact[has].sum()} = {exact[has].mean():.3f}",
                 "source has name (token named)": f"{(named & has).sum()}",
                 "match / both named": f"{m[has & named].sum()}/{(has & named).sum()} = {m[has & named].mean():.3f}",
                 "source named while token [nan]": f"{(named & ~has).sum()}/{(~has).sum()}"})
print(pd.DataFrame(rows).to_string(index=False))
anyc = res[[n + "_match" for n in src]].any(axis=1)
print(f"\nmatch by at least one source: {anyc[has.values].sum()}/{has.sum()} = {anyc[has.values].mean():.3f}; by none: {(~anyc[has.values]).sum()}")
print("matching combination counts (named tokens):")
combo = res[has.values][[n + "_match" for n in src]].apply(lambda r: "+".join(n for n in src if r[n + "_match"]) or "none", axis=1)
print(combo.value_counts().to_string())
print("\nby old key_coverage (named tokens, match rate):")
print(res[has.values].groupby("key_coverage")[[n + "_match" for n in src]].mean().round(3).assign(n=res[has.values].key_coverage.value_counts()).to_string())
res.to_csv(H / "coreid_topo_compare.csv", index=False)

# suffix-tolerant: 'tfz-d' -> 'tfz', 'sqc891' -> 'sqc' (coreid token seems to drop RCSR suffix / EPINET number)
def base(n):
    n = n.split("-")[0]
    return re.sub(r"^(sqc)\d+$", r"\1", n)
print("\nsuffix-tolerant match / named-token:")
for name, s in src.items():
    m = pd.Series([t in {base(x) for x in xs} for t, xs in zip(tok, s)], index=a.index)
    print(f"  {name:15s} {m[has].sum()}/{has.sum()} = {m[has].mean():.3f}")
    if name == "CN SingleNodes":
        left = res[has.values & ~m.values][["coreid", "coreid_topo", "CN SingleNodes", "CN AllNodes", "mofid-v1"]]
        print(left.to_string(index=False))
