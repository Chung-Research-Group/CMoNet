#!/usr/bin/env python3
"""Independent check of cv5/splits: re-reads files from disk, shares no code with make_folds.py. Writes fold_stats.csv in the checked dir.
Package copy (group file data/splits/split_assignment_new.csv).
Usage: verify_folds_new.py [splits_dir]. Exit 1 if an integrity check or the pre-set criterion fails."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, json, sys
from collections import Counter
from pathlib import Path
import pandas as pd
PKG = legacy('MEFNet_package'); S = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else PKG / 'data/splits/group'
a = pd.read_csv(PKG / 'data/splits/split_assignment_new.csv').set_index('coreid')
lab = a['KH_Label_binary']; grp = a['group_id']
F = [json.loads((S / f'split_fold{k}.json').read_text()) for k in range(5)]
rows, fail = [], []
def check(c, msg):
    print(('OK  ' if c else 'FAIL'), msg)
    if not c: fail.append(msg)
for k, f in enumerate(F):
    for n in ('train', 'val', 'test'):
        ids = f[n]; u = a.loc[ids]
        units = u.groupby(['group_id', 'KH_Label_binary']).ngroups
        gl = u.groupby('group_id')['KH_Label_binary'].mean()
        ui = u.drop_duplicates(['group_id', 'KH_Label_binary'])
        mix = sum(1 for g in gl if 0 < g < 1)
        pm = json.loads((S / f'pmt/fold{k}/{n}_hydrophobicity.json').read_text())
        mo = [r[0] for r in csv.reader(open(S / f'moformer/fold{k}/{n}.csv', encoding='utf-8')) if r]
        rows.append(dict(fold=k, set=n, n_structures=len(ids), n_groups=u['group_id'].nunique(), n_units=units, n_mixed_groups=mix,
                         hydrophilic_structures=int(lab[ids].sum()), hydrophobic_structures=int((lab[ids]==0).sum()),
                         hydrophilic_frac_structure=round(lab[ids].mean(), 4),
                         hydrophilic_frac_group_majority=round((gl >= .5).mean(), 4),
                         hydrophilic_frac_unit=round(ui['KH_Label_binary'].mean(), 4), n_pmt=len(pm), n_moformer=len(mo)))
    T, V, Te = [set(grp[f[n]]) for n in ('train', 'val', 'test')]
    check(not (T & V or T & Te or V & Te), f'fold{k}: group overlap train/val/test = {len(T&V)},{len(T&Te)},{len(V&Te)}')
    st = f['train'] + f['val'] + f['test']
    check(len(st) == len(a) and set(st) == set(a.index), f'fold{k}: train+val+test = all {len(a)} structures, each once')
    check(len(T | V | Te) == a['group_id'].nunique(), f'fold{k}: all groups present')
tc = Counter(m for f in F for m in f['test'])
check(set(tc) == set(a.index) and set(tc.values()) == {1}, f'test union = all {len(a)} structures, each exactly once')
gt = Counter(g for f in F for g in set(grp[f['test']]))
check(len(gt) == a['group_id'].nunique() and set(gt.values()) == {1}, f'test union = all {a["group_id"].nunique()} groups, each exactly once')
pd.DataFrame(rows).to_csv(S / 'fold_stats.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
# Pre-set criterion: structure-level hydrophilic fraction 26.7 +/- 1 %p in every set; test size 522 +/- 10 %
crit = []
for r in rows:
    p = 100 * r['hydrophilic_structures'] / r['n_structures']
    if abs(p - 26.7) > 1.0: crit.append(f"fold{r['fold']} {r['set']} hydrophilic {p:.2f}%")
    if r['set'] == 'test' and not 522 * .9 <= r['n_structures'] <= 522 * 1.1: crit.append(f"fold{r['fold']} test size {r['n_structures']}")
print('CRITERION (26.7+/-1 %p, test 469.8-574.2):', 'PASS' if not crit else 'FAIL ' + '; '.join(crit))
print('FAILURES:', fail or 'none')
sys.exit(1 if fail or crit else 0)
