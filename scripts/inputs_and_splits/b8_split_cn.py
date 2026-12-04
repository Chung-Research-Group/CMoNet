#!/usr/bin/env python3
"""Instruction 18, steps 1c-3: CrystalNets (CN) groups of the 65 added structures, split_v2keep_cn, checks.
Groups: grouping_cn/groups_2676/split_assignment_new.csv (make_groups_2676.py: paper rule on paper 2,611 + 65 added; the
paper 2,611 partition and group ids are unchanged, checked). Class of each added structure:
  (a) its CN group contains common (paper) structures, (b) its CN group contains only added structures (>= 2),
  (c) singleton; CN failure -> kept at its split_v2keep place (none failed).
split_v2keep_cn: the 2,609 common keep the paper assignment (8:1:1 legacy split_assignment_old.csv; cv5 = group
split_fold{k}.json, train/val/test of every fold). Added, in priority order:
  (a) the assignment of the common structures of the group (8:1:1: majority, conflicts flagged; cv5: one test fold per
      CN group in the paper, roles copied fold by fold from a group member of that test fold, conflicts flagged)
  (b)/(c) whole group placed together, groups in coreid order of their first member, class-balanced greedy:
      cv5 test fold = fold with the fewest structures of the group's majority class among the current test sets
      (ties: numpy default_rng(42) choice); in each other fold val if val holds < 1/8 of that class's non-test
      structures, else train; 8:1:1 = split with the largest deficit vs 0.8/0.1/0.1 for that class (ties: rng).
The 2 structures removed in v3 are not in the split (they stay in the grouping only).
Checks: leakage under CN groups (2,676 grouping) and v3 MOFid groups (bundle group_id), fold sizes / hydrophilic share vs
the paper split, changes vs split_v2keep. Outputs: split_v2keep_cn/, checks/b8_*"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); P = ROOT / 'MEFNet_package/data'
S = ROOT / 'revision/stageB_input'; B = S / 'mefnet_v3_stageB_20261125'; O = S / 'checks'; K = S / 'split_v2keep_cn'
FOLDS, SPL = range(5), ('train', 'val', 'test'); rng = np.random.default_rng(42)
cn = pd.read_csv(S / 'grouping_cn/groups_2676/split_assignment_new.csv').set_index('coreid').group_id
v3a = pd.read_csv(B / 'splits/noOMS/split_8_1_1/split_assignment.csv').set_index('coreid')
lab = v3a.KH_Label_binary.astype(int); g3 = v3a.group_id
add = sorted(pd.read_csv(B / 'lists/added_65_vs_paper.csv').coreid)
leg = pd.read_csv(P / 'splits/legacy/split_assignment_old.csv').set_index('coreid')
C = sorted(set(v3a.index) & set(leg.index)); ids = sorted(v3a.index); removed = sorted(set(leg.index) - set(v3a.index))
cnfail = [i for i in add if i not in cn.index]


def fold_assign(path):
    d = json.loads(Path(path).read_text()); return {i: s for s in SPL for i in d[s]}


pcv = {k: fold_assign(P / f'splits/group/split_fold{k}.json') for k in FOLDS}
ptf = {i: next(k for k in FOLDS if pcv[k][i] == 'test') for i in pcv[0]}
old = {'8:1:1': pd.read_csv(S / 'split_v2keep/split_8_1_1/split_assignment.csv').set_index('coreid').split.to_dict(),
       **{k: fold_assign(S / f'split_v2keep/cv5_folds/split_fold{k}.json') for k in FOLDS}}

# ---- (a)/(b)/(c)
T = []
for i in add:
    if i in cnfail:
        T.append(dict(coreid=i, cls='CN failed')); continue
    mates = [j for j in cn.index[cn == cn[i]] if j != i]
    com = [j for j in mates if j in C]; rem = [j for j in mates if j in removed]; adm = [j for j in mates if j in add]
    T.append(dict(coreid=i, label=int(lab[i]), cn_group=int(cn[i]), n_mates=len(mates), n_common_mates=len(com), n_added_mates=len(adm),
                  n_removed_mates=len(rem), cls='(a) existing CN group' if com else ('(b) added-only group' if adm else
                  ('(c) singleton' if not rem else '(c) only with a removed structure')),
                  paper_test_folds_of_mates='|'.join(sorted({str(ptf[j]) for j in com})),
                  paper_811_of_mates='|'.join(sorted({leg.split[j] for j in com})), v3_mofid_group=int(g3[i])))
T = pd.DataFrame(T)

# ---- split_v2keep_cn
s811 = {i: leg.split[i] for i in C}; cvk = {k: {i: pcv[k][i] for i in C} for k in FOLDS}; how = {}
tgt = dict(train=.8, val=.1, test=.1)
for i in add:
    if i in how:
        continue
    if i in cnfail:
        s811[i] = old['8:1:1'][i]
        for k in FOLDS:
            cvk[k][i] = old[k][i]
        how[i] = dict(rule='CN failed: split_v2keep place kept'); continue
    grp = [j for j in cn.index[cn == cn[i]]]
    com = [j for j in grp if j in C]; members = sorted(j for j in grp if j in add)
    if com:
        v = Counter(s811[j] for j in com); tf = Counter(ptf[j] for j in com)
        ref = next(j for j in com if ptf[j] == tf.most_common(1)[0][0])
        for m in members:
            s811[m] = v.most_common(1)[0][0]
            for k in FOLDS:
                cvk[k][m] = cvk[k][ref]
            how[m] = dict(rule='(a) paper assignment of the CN group', conflict_811=len(v) > 1, conflict_testfold=len(tf) > 1)
        continue
    y = Counter(int(lab[m]) for m in members).most_common(1)[0][0]
    cur = [j for j in cvk[0]]
    tc = Counter(next(k for k in FOLDS if cvk[k][j] == 'test') for j in cur if lab[j] == y)
    mn = min(tc[k] for k in FOLDS); tf = int(rng.choice([k for k in FOLDS if tc[k] == mn]))
    c811 = Counter(s811[j] for j in s811 if lab[j] == y); n = sum(c811.values()) + len(members)
    dfc = {s: tgt[s] - c811[s] / n for s in SPL}; mx = max(dfc.values()); sp = str(rng.choice([s for s in SPL if np.isclose(dfc[s], mx)]))
    roles = {}
    for k in FOLDS:
        if k == tf:
            roles[k] = 'test'; continue
        nt = [j for j in cvk[k] if lab[j] == y and cvk[k][j] != 'test']; nv = sum(cvk[k][j] == 'val' for j in nt)
        roles[k] = 'val' if nv + len(members) <= (len(nt) + len(members)) / 8 else 'train'
    for m in members:
        s811[m] = sp
        for k in FOLDS:
            cvk[k][m] = roles[k]
        how[m] = dict(rule='(b) added-only CN group, class-balanced' if len(members) > 1 else '(c) singleton, class-balanced',
                      conflict_811=False, conflict_testfold=False)
H = pd.DataFrame([dict(coreid=i, **how[i], split_8_1_1=s811[i], cv5_test_fold=next(k for k in FOLDS if cvk[k][i] == 'test'),
                       **{f'fold{k}': cvk[k][i] for k in FOLDS}) for i in add])
T = T.merge(H, on='coreid'); (K / 'split_8_1_1').mkdir(parents=True, exist_ok=True); (K / 'cv5_folds').mkdir(exist_ok=True)
T.to_csv(K / 'assignment_65.csv', index=False); T.to_csv(O / 'b8_added65_cn_groups.csv', index=False)
pd.DataFrame(dict(coreid=ids, cn_group_id=[int(cn[i]) for i in ids], v3_mofid_group_id=[int(g3[i]) for i in ids], split=[s811[i] for i in ids],
                  KH_Label_binary=[int(lab[i]) for i in ids], added=[i in add for i in ids])).to_csv(K / 'split_8_1_1/split_assignment.csv', index=False)
meta = dict(name='split_v2keep_cn', note='instruction 18: paper assignment for the 2,609 common; 65 added by CrystalNets group (paper rule, '
            'grouping_cn/groups_2676) or class-balanced (rng 42); see split_v2keep_cn/assignment_65.csv',
            group_file='revision/stageB_input/grouping_cn/groups_2676/split_assignment_new.csv', n_structures=len(ids))
json.dump(dict(meta, ratio='8:1:1', source='MEFNet_package/data/splits/legacy/split_assignment_old.csv', counts={s: sum(s811[i] == s for i in ids) for s in SPL},
               **{s: sorted(i for i in ids if s811[i] == s) for s in SPL}), open(K / 'split_8_1_1/split.json', 'w'), indent=1)
for k in FOLDS:
    json.dump(dict(meta, fold=k, n_folds=5, ratio='70:10:20 (paper folds kept)', source=f'MEFNet_package/data/splits/group/split_fold{k}.json',
                   counts={s: sum(cvk[k][i] == s for i in ids) for s in SPL}, **{s: sorted(i for i in ids if cvk[k][i] == s) for s in SPL}),
              open(K / f'cv5_folds/split_fold{k}.json', 'w'), indent=1)

# ---- checks
def leak(a, grp, ids_):
    t = pd.DataFrame(dict(g=[grp[i] for i in ids_], s=[a[i] for i in ids_], ad=[i in add for i in ids_]))
    r = t.groupby('g').agg(s=('s', lambda x: set(x)), ad=('ad', 'any'))
    tt = r.s.apply(lambda x: {'train', 'test'} <= x); vt = r.s.apply(lambda x: {'val', 'test'} <= x); tv = r.s.apply(lambda x: {'train', 'val'} <= x)
    return f'{tt.sum()} ({(tt & r.ad).sum()})', f'{vt.sum()} ({(vt & r.ad).sum()})', f'{tv.sum()} ({(tv & r.ad).sum()})'


paper = {'8:1:1': leg.split.to_dict(), **{k: pcv[k] for k in FOLDS}}; pids = sorted(leg.index)
new = {'8:1:1': s811, **{k: cvk[k] for k in FOLDS}}
R = []
for part in ['8:1:1'] + list(FOLDS):
    name = part if part == '8:1:1' else f'cv5 fold{part}'
    for sname, a, ii in (('paper (2,611)', paper[part], pids), ('split_v2keep_cn (2,674)', new[part], ids)):
        row = dict(part=name, split=sname)
        for s in SPL:
            m = [i for i in ii if a[i] == s]; row[f'n_{s}'] = len(m)
            row[f'hydrophilic_{s}'] = round(float(np.mean([int(leg.KH_Label_binary.get(i, lab.get(i))) for i in m])), 4)
        row['CN leak train-test'], row['CN leak val-test'], row['CN leak train-val'] = leak(a, cn.to_dict(), ii)
        if sname.startswith('split'):
            row['MOFid(v3) leak train-test'], row['MOFid(v3) leak val-test'], row['MOFid(v3) leak train-val'] = leak(a, g3.to_dict(), ii)
            row['changed vs split_v2keep'] = int(sum(a[i] != old[part][i] for i in ids))
        R.append(row)
R = pd.DataFrame(R); R.to_csv(O / 'b8_split_cn_table.csv', index=False)
(O / 'b8_split_cn_table.md').write_text('Leak = number of groups with members in both sets (in brackets: of them, groups containing an added structure). '
    'CN = CrystalNets groups of grouping_cn/groups_2676 (paper rule; paper 2,611 groups unchanged). MOFid(v3) = bundle group_id.\n\n' + R.to_markdown(index=False) + '\n')
out = dict(cls=T.cls.value_counts().to_dict(), cn_failed=cnfail, rules=T.rule.value_counts().to_dict(),
           conflicts=dict(s811=int(T.conflict_811.sum()), testfold=int(T.conflict_testfold.sum())),
           added_mates_span_test_folds=int((T.paper_test_folds_of_mates.fillna('').str.count(r'\|') > 0).sum()),
           n_changed_structures_vs_v2keep=int(sum(any(new[p][i] != old[p][i] for p in new) for i in add)),
           changed_common_vs_v2keep=int(sum(any(new[p][i] != old[p][i] for p in new) for i in C)))
json.dump(out, open(O / 'b8_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print(R.to_string(index=False))
