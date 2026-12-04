#!/usr/bin/env python3
"""Instruction 20, step 2: the other stage B splits on the split_v2keep_cn principle (paper assignment of the 2,609 common
structures kept; the 65 added placed by each split's own rule; the 2 removed dropped).
  * charge control (R48): the paper R48 runs use the group cv5 folds -> split_v2keep_cn/cv5_folds (no new split).
  * ungrouped (Figure 4): paper MEFNet_package/data/splits/ungrouped/split_fold{k}.json (random StratifiedKFold, 1/8 of
    the rest as val). Added: random, stratified by label: per class, test folds by a seeded permutation dealt round-robin
    starting at the fold with the fewest structures of that class; in each other fold val for a random 1/8 share
    (rounded so that val stays closest to 1/8 of that class's non-test structures), else train. numpy default_rng(42).
  * time split (R49): paper revision/R49_time_split/splits/time_assignment.csv (group year = earliest known coreid year of
    the CrystalNets group, '0000' unknown; all-unknown groups excluded; < 2019 train+val, >= 2019 test). Added, in the
    stage B CrystalNets grouping (grouping_cn/groups_2676): (a) in a paper group -> that group's part; if the added
    structure would change the paper group year it is excluded (instruction 20 supplement, like the unknown years); otherwise group year of its own (added-only) group: unknown ->
    excluded, >= 2019 -> test, < 2019 -> train/val with val for the class share closest to the paper val share.
Outputs: split_other/{ungrouped/split_fold{k}.json, time/split_time.json, time/time_assignment.csv, added65_*.csv,
summary.json}"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); P = ROOT / 'MEFNet_package/data'; REV = ROOT / 'revision'
S = REV / 'stageB_input'; B = S / 'mefnet_v3_stageB_20261125'; O = S / 'split_other'; FOLDS, SPL = range(5), ('train', 'val', 'test')
rng = np.random.default_rng(42)
v3a = pd.read_csv(B / 'splits/noOMS/split_8_1_1/split_assignment.csv').set_index('coreid'); lab = v3a.KH_Label_binary.astype(int)
add = sorted(pd.read_csv(B / 'lists/added_65_vs_paper.csv').coreid); ids = sorted(v3a.index); C = sorted(set(ids) - set(add))
cn = pd.read_csv(S / 'grouping_cn/groups_2676/split_assignment_new.csv').set_index('coreid').group_id
out = {}

# ---------------- ungrouped
(O / 'ungrouped').mkdir(parents=True, exist_ok=True)
pu = {k: json.loads((P / f'splits/ungrouped/split_fold{k}.json').read_text()) for k in FOLDS}
ua = {k: {i: s for s in SPL for i in pu[k][s]} for k in FOLDS}
uk = {k: {i: ua[k][i] for i in C} for k in FOLDS}; rows = []
for y in (0, 1):
    new = [i for i in add if lab[i] == y]; new = [new[j] for j in rng.permutation(len(new))]
    cnt = {k: sum(1 for i in C if lab[i] == y and uk[k][i] == 'test') for k in FOLDS}
    order = sorted(FOLDS, key=lambda k: (cnt[k], k))
    for j, i in enumerate(new):
        tf = order[j % 5]
        for k in FOLDS:
            uk[k][i] = 'test' if k == tf else None
        rows.append(dict(coreid=i, label=y, test_fold=tf))
    for k in FOLDS:                                            # val for the share closest to 1/8 of the class's non-test
        nt = [i for i in uk[k] if lab[i] == y and uk[k][i] != 'test']; cand = [i for i in new if uk[k][i] is None]
        nv0 = sum(uk[k][i] == 'val' for i in nt if i not in new)
        nv = max(0, int(round(len(nt) / 8)) - nv0); pick = set(cand[j] for j in rng.permutation(len(cand))[:min(nv, len(cand))])
        for i in cand:
            uk[k][i] = 'val' if i in pick else 'train'
U = pd.DataFrame(rows).set_index('coreid')
for k in FOLDS:
    U[f'fold{k}'] = [uk[k][i] for i in U.index]
    meta = {x: pu[k][x] for x in pu[k] if x not in SPL and x != 'counts'}
    json.dump(dict(meta, name='ungrouped_v2keep', note='paper ungrouped fold kept for the 2,609 common; 65 added random stratified (rng 42), '
                   'see split_other/added65_ungrouped.csv', n_structures=len(ids), counts={s: sum(uk[k][i] == s for i in ids) for s in SPL},
                   **{s: sorted(i for i in ids if uk[k][i] == s) for s in SPL}), open(O / f'ungrouped/split_fold{k}.json', 'w'), indent=1)
U.to_csv(O / 'added65_ungrouped.csv')
out['ungrouped'] = {f'fold{k}': {s: [sum(uk[k][i] == s for i in ids), round(float(np.mean([lab[i] for i in ids if uk[k][i] == s])), 4)] for s in SPL} for k in FOLDS}
out['ungrouped_paper'] = {f'fold{k}': {s: [len(pu[k][s]), None] for s in SPL} for k in FOLDS}

# ---------------- time split
(O / 'time').mkdir(exist_ok=True)
ta = pd.read_csv(REV / 'R49_time_split/splits/time_assignment.csv').set_index('coreid')
yr = lambda i: int(i[:4])
part = {i: ta.part[i] for i in C}
gy = {}
for g, mem in cn.groupby(cn).groups.items():
    ys = [yr(i) for i in mem if yr(i) != 0]; gy[g] = min(ys) if ys else None
paper_gy = {}
for g, mem in cn.groupby(cn).groups.items():
    ys = [yr(i) for i in mem if i in C and yr(i) != 0]; paper_gy[g] = min(ys) if ys else None
trv = [i for i in C if part[i] in ('train', 'val')]; vshare = {y: np.mean([part[i] == 'val' for i in trv if lab[i] == y]) for y in (0, 1)}
rows = []
for i in add:
    g = cn[i]; com = [j for j in cn.index[cn == g] if j in C]
    if com:
        ps = sorted({part[j] for j in com}); p = ps[0] if len(ps) == 1 else pd.Series([part[j] for j in com]).mode()[0]
        if p in ('train', 'val'):
            p = 'train' if 'train' in ps else p
        rule = '(a) paper CN group part'; flag = gy[g] != paper_gy[g]
        if flag:                                       # instruction 20 supplement: would change the paper group year -> excluded
            p, rule = 'excluded', '(a) excluded: added structure would change the paper group year'
    else:
        y = gy[g]; flag = False
        if y is None:
            p, rule = 'excluded', 'own group year unknown (0000)'
        elif y >= 2019:
            p, rule = 'test', 'own group year >= 2019'
        else:
            nv = sum(part[j] == 'val' for j in part if lab[j] == lab[i]); nt = sum(part[j] in ('train', 'val') for j in part if lab[j] == lab[i])
            p = 'val' if (nv + 1) / (nt + 1) <= vshare[lab[i]] else 'train'; rule = 'own group year < 2019'
    part[i] = p
    rows.append(dict(coreid=i, label=int(lab[i]), year=yr(i), cn_group=int(g), group_year_now=gy[g], group_year_paper=paper_gy[g],
                     n_common_mates=len(com), part=p, rule=rule, group_year_would_change=flag))
Tm = pd.DataFrame(rows); Tm.to_csv(O / 'added65_time.csv', index=False)
pd.DataFrame(dict(coreid=ids, cn_group_id=[int(cn[i]) for i in ids], KH_Label_binary=[int(lab[i]) for i in ids], yr=[yr(i) for i in ids],
                  part=[part[i] for i in ids], added=[i in add for i in ids])).to_csv(O / 'time/time_assignment.csv', index=False)
ps = json.loads((REV / 'R49_time_split/splits/split_time.json').read_text())
json.dump(dict(rule=ps['rule'] + ' | stage B: paper parts kept for the 2,609 common; 65 added by their CN group (see split_other/added65_time.csv)',
               group_file=str(S / 'grouping_cn/groups_2676/split_assignment_new.csv'), excluded=sum(part[i] == 'excluded' for i in ids),
               counts={s: sum(part[i] == s for i in ids) for s in SPL}, **{s: sorted(i for i in ids if part[i] == s) for s in SPL}),
          open(O / 'time/split_time.json', 'w'), indent=1)
out['time'] = {s: [sum(part[i] == s for i in ids), round(float(np.mean([lab[i] for i in ids if part[i] == s])), 4)] for s in SPL}
out['time']['excluded'] = sum(part[i] == 'excluded' for i in ids)
out['time_paper'] = {**{s: [int((ta.part == s).sum()), round(float(ta.KH_Label_binary[ta.part == s].mean()), 4)] for s in SPL}, 'excluded': int((ta.part == 'excluded').sum()) if 'excluded' in set(ta.part) else ps.get('excluded')}
out['time_added65'] = Tm.part.value_counts().to_dict(); out['time_added65_rules'] = Tm.rule.value_counts().to_dict()
out['time_group_year_would_change'] = int(Tm.group_year_would_change.sum())
# leakage check of the time split under CN groups (train/val vs test)
t = pd.DataFrame(dict(g=[cn[i] for i in ids], p=[part[i] for i in ids])); t = t[t.p != 'excluded']
out['time_cn_groups_in_trainval_and_test'] = int(t.groupby('g').p.agg(lambda x: bool({'test'} & set(x)) and bool({'train', 'val'} & set(x))).sum())
json.dump(out, open(O / 'summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
