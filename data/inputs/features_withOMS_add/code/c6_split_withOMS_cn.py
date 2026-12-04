#!/usr/bin/env python3
"""withOMS step 6: split_withOMS_cn (cv5, 5,132 = paper R33 4,906 - 2 removed + 228 added), rule of code/b8_split_cn.py.
Groups: grouping_cn/groups_withOMS/split_assignment_new.csv (make_groups_5132.py: R33 rule on the 4,906 + 228; the 2 removed
stay in the grouping only). Paper R33 cv5 assignment: R33_oms/splits/group/split_fold{k}.json (kept for the 4,904).
Class of each added structure: (a) its CN group contains kept paper structures, (b) only added structures (>= 2),
(c) singleton (or only with a removed structure).
  (a) roles copied fold by fold from a kept paper member of the group's (most common) paper test fold; conflicts flagged
  (b)/(c) whole group together, groups in coreid order of their first member, class-balanced greedy: test fold = fold with
      the fewest structures of the group's majority class among the current test sets (ties: numpy default_rng(42) choice);
      in each other fold val if val holds < 1/8 of that class's non-test structures (paper val share 1/8), else train.
Checks: paper group ids unchanged; CN leakage (train-test, val-test, train-val) per fold for the paper split and the new split;
each structure in test exactly once; counts / hydrophilic share vs paper; MOFid(v3 bundle withOMS group_id) leakage (info).
Outputs: split_withOMS_cn/cv5_folds/split_fold{k}.json, split_withOMS_cn/assignment_228.csv, withOMS_check/c6_*"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); R33 = ROOT / 'revision/R33_oms'; S = ROOT / 'revision/stageB_input'
B = S / 'mefnet_v3_stageB_20261125'; W = S / 'withOMS_bundle/mefnet_v3_withOMS_add_20261126'; O = S / 'withOMS_check'; K = S / 'split_withOMS_cn'
FOLDS, SPL = range(5), ('train', 'val', 'test'); rng = np.random.default_rng(42)
GF = S / 'grouping_cn/groups_withOMS/split_assignment_new.csv'
G = pd.read_csv(GF).set_index('coreid'); cn = G.group_id
G0 = pd.read_csv(R33 / 'grouping/groups_4906/split_assignment_new.csv').set_index('coreid')
lab = pd.read_csv(S / 'features_withOMS_add/labels_withOMS_5132.csv').set_index('mof_id').label.astype(int)
plab = pd.read_csv(R33 / 'labels_withOMS_binary.csv').set_index('mof_id').label.astype(int)
add = sorted(pd.read_csv(W / 'lists/added_228_withOMS_vs_paper.csv').coreid); removed = sorted(pd.read_csv(W / 'lists/removed_2_withOMS_vs_paper.csv').coreid)
g3 = pd.read_csv(B / 'splits/withOMS/split_8_1_1/split_assignment.csv').set_index('coreid').group_id
chk = dict(group_rows=len(G), paper_group_ids_unchanged=bool((cn[G0.index] == G0.group_id).all()),
           paper_group_lines_byte_identical=GF.read_text().splitlines()[:4907] == (R33 / 'grouping/groups_4906/split_assignment_new.csv').read_text().splitlines(),
           n_groups_paper=int(G0.group_id.nunique()), n_groups_all=int(cn.nunique()), n_groups_5132=int(cn.drop(removed).nunique()))
assert chk['paper_group_ids_unchanged']


def fold_assign(path):
    d = json.loads(Path(path).read_text()); return {i: s for s in SPL for i in d[s]}


pcv = {k: fold_assign(R33 / f'splits/group/split_fold{k}.json') for k in FOLDS}
assert all(set(pcv[k]) == set(plab.index) for k in FOLDS)
ptf = {i: next(k for k in FOLDS if pcv[k][i] == 'test') for i in pcv[0]}
chk['paper_each_in_test_once'] = all(sum(pcv[k][i] == 'test' for k in FOLDS) == 1 for i in pcv[0])
C = sorted(set(plab.index) - set(removed)); ids = sorted(C + add); assert len(ids) == 5132 and set(ids) == set(lab.index)

T = []
for i in add:
    mates = [j for j in cn.index[cn == cn[i]] if j != i]
    com = [j for j in mates if j in C]; rem = [j for j in mates if j in removed]; adm = [j for j in mates if j in add]
    T.append(dict(coreid=i, label=int(lab[i]), cn_group=int(cn[i]), n_mates=len(mates), n_common_mates=len(com), n_added_mates=len(adm),
                  n_removed_mates=len(rem), cls='(a) existing CN group' if com else ('(b) added-only group' if adm else
                  ('(c) singleton' if not rem else '(c) only with a removed structure')),
                  paper_test_folds_of_mates='|'.join(sorted({str(ptf[j]) for j in com})), v3_mofid_group=int(g3[i])))
T = pd.DataFrame(T)

cvk = {k: {i: pcv[k][i] for i in C} for k in FOLDS}; how = {}
for i in add:
    if i in how:
        continue
    grp = list(cn.index[cn == cn[i]])
    com = [j for j in grp if j in C]; members = sorted(j for j in grp if j in add)
    if com:
        tf = Counter(ptf[j] for j in com); ref = next(j for j in com if ptf[j] == tf.most_common(1)[0][0])
        roles_com = {tuple(pcv[k][j] for k in FOLDS) for j in com}
        for m in members:
            for k in FOLDS:
                cvk[k][m] = cvk[k][ref]
            how[m] = dict(rule='(a) paper assignment of the CN group', conflict_testfold=len(tf) > 1, conflict_roles=len(roles_com) > 1)
        continue
    y = Counter(int(lab[m]) for m in members).most_common(1)[0][0]
    tc = Counter(next(k for k in FOLDS if cvk[k][j] == 'test') for j in cvk[0] if lab[j] == y)
    mn = min(tc[k] for k in FOLDS); tf = int(rng.choice([k for k in FOLDS if tc[k] == mn]))
    roles = {}
    for k in FOLDS:
        if k == tf:
            roles[k] = 'test'; continue
        nt = [j for j in cvk[k] if lab[j] == y and cvk[k][j] != 'test']; nv = sum(cvk[k][j] == 'val' for j in nt)
        roles[k] = 'val' if nv + len(members) <= (len(nt) + len(members)) / 8 else 'train'
    for m in members:
        for k in FOLDS:
            cvk[k][m] = roles[k]
        how[m] = dict(rule='(b) added-only CN group, class-balanced' if len(members) > 1 else '(c) singleton, class-balanced',
                      conflict_testfold=False, conflict_roles=False)
H = pd.DataFrame([dict(coreid=i, **how[i], cv5_test_fold=next(k for k in FOLDS if cvk[k][i] == 'test'), **{f'fold{k}': cvk[k][i] for k in FOLDS}) for i in add])
T = T.merge(H, on='coreid'); (K / 'cv5_folds').mkdir(parents=True, exist_ok=True)
T.to_csv(K / 'assignment_228.csv', index=False); T.to_csv(O / 'c6_added228_cn_groups.csv', index=False)
meta = dict(name='split_withOMS_cn', note='stage B withOMS: paper R33 assignment for the 4,904 kept; 228 added by CrystalNets group '
            '(R33 rule, grouping_cn/groups_withOMS) or class-balanced (rng 42), rule of code/b8_split_cn.py; see split_withOMS_cn/assignment_228.csv',
            group_file='revision/stageB_input/grouping_cn/groups_withOMS/split_assignment_new.csv', n_structures=len(ids),
            label_file='revision/stageB_input/features_withOMS_add/labels_withOMS_5132.csv', ratio='70:10:20 (paper R33 folds kept; 1/8 of the rest as val)')
for k in FOLDS:
    json.dump(dict(meta, fold=k, n_folds=5, source=f'revision/R33_oms/splits/group/split_fold{k}.json',
                   counts={s: sum(cvk[k][i] == s for i in ids) for s in SPL}, **{s: sorted(i for i in ids if cvk[k][i] == s) for s in SPL}),
              open(K / f'cv5_folds/split_fold{k}.json', 'w'), indent=1)


def leak(a, grp, ids_):
    t = pd.DataFrame(dict(g=[grp[i] for i in ids_], s=[a[i] for i in ids_], ad=[i in add for i in ids_]))
    r = t.groupby('g').agg(s=('s', lambda x: set(x)), ad=('ad', 'any'))
    tt = r.s.apply(lambda x: {'train', 'test'} <= x); vt = r.s.apply(lambda x: {'val', 'test'} <= x); tv = r.s.apply(lambda x: {'train', 'val'} <= x)
    return [int(tt.sum()), int((tt & r.ad).sum())], [int(vt.sum()), int((vt & r.ad).sum())], [int(tv.sum()), int((tv & r.ad).sum())]


R = []; pids = sorted(plab.index); cnd = cn.to_dict(); g0 = G0.group_id.to_dict()
for k in FOLDS:
    for sname, a, ii, grp in (('paper R33 (4,906)', pcv[k], pids, g0), ('split_withOMS_cn (5,132)', cvk[k], ids, cnd)):
        row = dict(fold=k, split=sname)
        for s in SPL:
            m = [i for i in ii if a[i] == s]; row[f'n_{s}'] = len(m)
            row[f'hydrophilic_{s}'] = round(float(np.mean([int(plab.get(i, lab.get(i))) for i in m])), 4)
        row['CN leak train-test'], row['CN leak val-test'], row['CN leak train-val'] = leak(a, grp, ii)
        if sname.startswith('split'):
            row['n_added_test'] = sum(cvk[k][i] == 'test' for i in add)
            row['MOFid(v3) leak train-test'], row['MOFid(v3) leak val-test'], row['MOFid(v3) leak train-val'] = leak(a, g3.to_dict(), ids)
            row['kept changed vs paper'] = int(sum(a[i] != pcv[k][i] for i in C))
        R.append(row)
R = pd.DataFrame(R); R.to_csv(O / 'c6_split_table.csv', index=False)
(O / 'c6_split_table.md').write_text('Leak = [number of groups with members in both sets, of them groups containing an added structure]. '
    'CN = CrystalNets groups (paper: R33 groups_4906; new: groups_withOMS, paper group ids unchanged). MOFid(v3) = bundle v3 withOMS group_id (info only).\n\n'
    + R.to_markdown(index=False) + '\n')
new_once = all(sum(cvk[k][i] == 'test' for k in FOLDS) == 1 for i in ids)
cn_leak_tt_vt = int(sum(r['CN leak train-test'][0] + r['CN leak val-test'][0] for _, r in R[R.split.str.startswith('split')].iterrows()))
chk.update(cls=T.cls.value_counts().to_dict(), rules=T.rule.value_counts().to_dict(), conflicts_testfold=int(T.conflict_testfold.sum()),
           conflicts_roles=int(T.conflict_roles.sum()), new_each_in_test_once=new_once, new_cn_leak_trainval_vs_test_total=cn_leak_tt_vt,
           added_label_by_cls=T.groupby('cls').label.agg(['size', 'sum']).to_dict('index'),
           added_test_fold_counts=T.cv5_test_fold.value_counts().sort_index().to_dict(),
           overall_hydrophilic_paper=round(float(plab.mean()), 4), overall_hydrophilic_new=round(float(lab[ids].mean()), 4))
json.dump(chk, open(O / 'c6_summary.json', 'w'), indent=1, default=str); print(json.dumps(chk, indent=1, default=str)); print(R.to_string(index=False))
assert new_once and cn_leak_tt_vt == 0, 'CHECK FAILED'
