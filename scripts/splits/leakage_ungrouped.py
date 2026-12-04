"""Leakage of the ungrouped splits (data/splits/ungrouped) under the new groups:
test structures whose new group_id also occurs in train / val of the same fold. Old groups shown for comparison."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import pandas as pd
PKG = legacy('MEFNet_package')
new = pd.read_csv(PKG / "data/splits/split_assignment_new.csv").set_index("coreid").group_id
old = pd.read_csv(PKG / "data/splits/legacy/split_assignment_old.csv").set_index("coreid").group_id
rows = []
for k in range(5):
    s = json.loads((PKG / f"data/splits/ungrouped/split_fold{k}.json").read_text())
    for name, g in (("new", new), ("old", old)):
        tr, va = set(g[s["train"]]), set(g[s["val"]])
        t = g[s["test"]]
        a, b = t.isin(tr), t.isin(va)
        rows.append(dict(fold=k, groups=name, n_test=len(t), in_train=int(a.sum()), in_val=int(b.sum()),
                         in_train_or_val=int((a | b).sum()), frac=round((a | b).mean(), 4)))
d = pd.DataFrame(rows); d.to_csv(PKG / "results/analysis/leakage_ungrouped_test.csv", index=False)
print(d.to_string(index=False))
for name, x in d.groupby("groups", sort=False):
    print(f"{name}: total {x.in_train_or_val.sum()}/{x.n_test.sum()} = {x.in_train_or_val.sum()/x.n_test.sum():.4f}")
