#!/usr/bin/env python3
"""Instruction 17, step 4: v3 noOMS list, split comparison (paper vs v3), alternative split split_v2keep, leakage table,
withOMS additions. No training.
Splits compared (common 2,609 structures):
  paper 8:1:1 = MEFNet_package/data/splits/legacy/split_assignment_old.csv (MOFid key groups, 1,967 groups)
  paper cv5   = MEFNet_package/data/splits/group/split_fold{k}.json (CrystalNets final groups, split_assignment_new.csv,
                1,571 groups; the splits of every group CV result)
  v3 8:1:1 / cv5 = bundle splits/noOMS/{split_8_1_1/split_assignment.csv, cv5_folds/split_fold{k}.json} (v3 groups: MOFid
                metal|linker|topology key, unknown topology -> singleton, 2,023 groups; the bundle's group_id)
Groups for the leakage check: v3 group (bundle, all 2,674), paper CrystalNets group (2,609 common only) and paper legacy
group (2,609 common only).
split_v2keep: the 2,609 keep their paper assignment (8:1:1 legacy; cv5 group folds, train/val/test of every fold). Each of
the 65 added: if its v3 group contains common structures -> the assignment of those structures (majority; conflicts listed);
otherwise (no common mate) the whole v3 group of added structures is placed together (first member by coreid order),
class-balanced greedy: 8:1:1 -> the split furthest below its 8:1:1 target for that class; cv5 -> test fold with
the fewest structures of that class, then in each other fold val if val is below 1/8 of the non-test structures of that
class, else train. Processed in coreid order (deterministic).
Outputs: checks/b4_*.csv|json, split_v2keep/{split_8_1_1/split_assignment.csv, split.json, cv5_folds/split_fold{k}.json,
assignment_65.csv}, lists/v3_noOMS_2674.csv, lists/withOMS_v3_not_in_paper.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); P = ROOT / 'MEFNet_package/data'
S = ROOT / 'revision/stageB_input'; B = S / 'mefnet_v3_stageB_20261125'; O = S / 'checks'; K = S / 'split_v2keep'
(S / 'lists').mkdir(exist_ok=True); FOLDS = range(5); SPL = ('train', 'val', 'test')
v3a = pd.read_csv(B / 'splits/noOMS/split_8_1_1/split_assignment.csv').set_index('coreid')
lab = v3a.KH_Label_binary.astype(int); g3 = v3a.group_id
add = sorted(pd.read_csv(B / 'lists/added_65_vs_paper.csv').coreid)
leg = pd.read_csv(P / 'splits/legacy/split_assignment_old.csv').set_index('coreid')
cn = pd.read_csv(P / 'splits/split_assignment_new.csv').set_index('coreid').group_id
C = sorted(set(v3a.index) & set(leg.index)); assert len(C) == 2609 and len(v3a) == 2674 and len(add) == 65


def fold_assign(path):
    d = json.loads(Path(path).read_text()); return {i: s for s in SPL for i in d[s]}


pcv = {k: fold_assign(P / f'splits/group/split_fold{k}.json') for k in FOLDS}
vcv = {k: fold_assign(B / f'splits/noOMS/cv5_folds/split_fold{k}.json') for k in FOLDS}
ptf = {i: next(k for k in FOLDS if pcv[k].get(i) == 'test') for i in pcv[0]}
vtf = {i: next(k for k in FOLDS if vcv[k].get(i) == 'test') for i in vcv[0]}

# ---- v3 noOMS list and input files
F65 = S / 'features_65'; V2 = ROOT / 'revision/inputs_v2'; BEN = ROOT / 'cv5_work/MEFNet_classifier/3_Benchmark'
mf = pd.read_csv(B / 'mofid/mofid_v3_noOMS.csv').set_index('coreid')
rows = []
for i in v3a.index:
    new = i in add
    gd = (F65 / 'graphs' if new else V2 / 'graphs') / f'{i}.npz'
    gr = (F65 / 'grids_fixed05' if new else V2 / 'grids_fixed05') / f'{i}.npz'
    cg = (F65 / 'cgcnn_root/_graph_cache' if new else BEN / '1_CGCNN/data/cgcnn_root/_graph_cache') / f'{i}.npz'
    pt = (F65 / 'pmt_prepared/total' if new else P / 'benchmark/pmt_prepared/total')
    rows.append(dict(coreid=i, added=new, label=int(lab[i]), v3_group=int(g3[i]), graph=gd.exists(), grid=gr.exists(), cgcnn=cg.exists(),
                     pmt=all((pt / f'{i}{e}').exists() for e in ('.graphdata', '.grid', '.griddata16')),
                     mofid_v1=isinstance(mf['mofid-v1'].get(i), str) and ' MOFid-v' in mf['mofid-v1'].get(i)))
L = pd.DataFrame(rows); L.to_csv(S / 'lists/v3_noOMS_2674.csv', index=False)
inp = {c: int(L[c].sum()) for c in ('graph', 'grid', 'cgcnn', 'pmt', 'mofid_v1')}
inp_missing = {c: L.loc[~L[c], 'coreid'].tolist() for c in ('graph', 'grid', 'cgcnn', 'pmt', 'mofid_v1')}

# ---- paper vs v3 on the common 2,609
cmp = dict(n_common=len(C),
           s811_same=float(np.mean([leg.split[i] == v3a.split[i] for i in C])),
           s811_crosstab=pd.crosstab(leg.split[C], v3a.split[C]).to_dict(),
           cv5_same_test_fold=float(np.mean([ptf[i] == vtf[i] for i in C])), cv5_n_test_fold_changed=int(sum(ptf[i] != vtf[i] for i in C)),
           cv5_same_role_per_fold={k: float(np.mean([pcv[k][i] == vcv[k][i] for i in C])) for k in FOLDS})
# group-number agnostic: does v3 keep the paper groups intact? (a paper group split over several v3 groups / v.v.)
def purity(a, b):  # share of structures whose a-group maps to a single b-group
    t = pd.DataFrame(dict(a=a, b=b)); n = t.groupby('a').b.nunique(); return float(t.a.map(n).eq(1).mean()), int((n > 1).sum())
cmp['legacy_group_kept_in_v3'] = purity(leg.group_id[C].values, g3[C].values)
cmp['v3_group_kept_in_legacy'] = purity(g3[C].values, leg.group_id[C].values)
cmp['crystalnets_group_kept_in_v3'] = purity(cn[C].values, g3[C].values)
cmp['v3_group_kept_in_crystalnets'] = purity(g3[C].values, cn[C].values)
cmp['verdict'] = ('re-split (assignments re-drawn)' if cmp['s811_same'] < 0.95 or cmp['cv5_same_test_fold'] < 0.95 else 'kept + 65 added')

# ---- 65 added: topology / group membership
A = []
for i in add:
    mates = [j for j in g3.index[g3 == g3[i]] if j != i]; com = [j for j in mates if j in C]
    A.append(dict(coreid=i, label=int(lab[i]), v3_group=int(g3[i]), key_coverage=v3a.key_coverage[i], n_v3_group_mates=len(mates),
                  n_common_mates=len(com), crystalnets_groups_of_mates='|'.join(sorted({str(cn[j]) for j in com})),
                  legacy_groups_of_mates='|'.join(sorted({str(leg.group_id[j]) for j in com})),
                  v3_split=v3a.split[i], v3_test_fold=vtf[i]))
A = pd.DataFrame(A)

# ---- split_v2keep
s811 = {i: leg.split[i] for i in C}; cvk = {k: {i: pcv[k][i] for i in C} for k in FOLDS}; how = []; done_grp = {}
for _, r in A.iterrows():
    i = r.coreid; com = [j for j in g3.index[g3 == g3[i]] if j in C]
    if com:
        v = Counter(s811[j] for j in com); s811[i] = v.most_common(1)[0][0]
        tf = Counter(ptf[j] for j in com).most_common(1)[0][0]
        for k in FOLDS:
            cvk[k][i] = Counter(cvk[k][j] for j in com if ptf[j] == tf).most_common(1)[0][0]
        how.append(dict(coreid=i, rule='v3 group mates (common)', mates=len(com), conflict_811=len(v) > 1,
                        conflict_testfold=len({ptf[j] for j in com}) > 1, split_8_1_1=s811[i], cv5_test_fold=tf))
    elif g3[i] in done_grp:                              # an added v3-group mate was placed already -> same place
        f = done_grp[g3[i]]; s811[i] = s811[f]; tf = ptf[f]
        for k in FOLDS:
            cvk[k][i] = cvk[k][f]
        how.append(dict(coreid=i, rule=f'same v3 group as added {f}', mates=0, conflict_811=False, conflict_testfold=False,
                        split_8_1_1=s811[i], cv5_test_fold=tf))
    else:
        done_grp[g3[i]] = i
        y = lab[i]
        cnt = Counter(s811[j] for j in s811 if lab[j] == y); tot = sum(cnt.values()) + 1
        s811[i] = min(SPL, key=lambda s: cnt[s] / tot - dict(train=.8, val=.1, test=.1)[s])
        tcnt = Counter(ptf.get(j, next((k for k in FOLDS if cvk[k].get(j) == 'test'), None)) for j in cvk[0] if lab[j] == y)
        tf = min(FOLDS, key=lambda k: (tcnt[k], k))
        for k in FOLDS:
            if k == tf:
                cvk[k][i] = 'test'; continue
            nt = [j for j in cvk[k] if lab[j] == y and cvk[k][j] != 'test']; nv = sum(cvk[k][j] == 'val' for j in nt)
            cvk[k][i] = 'val' if nv < (len(nt) + 1) / 8 else 'train'
        how.append(dict(coreid=i, rule='class-balanced (no common v3 group mate)', mates=0, conflict_811=False, conflict_testfold=False,
                        split_8_1_1=s811[i], cv5_test_fold=tf))
    ptf[i] = next(k for k in FOLDS if cvk[k][i] == 'test')
H = pd.DataFrame(how); (K / 'split_8_1_1').mkdir(parents=True, exist_ok=True); (K / 'cv5_folds').mkdir(exist_ok=True)
A.merge(H, on='coreid').to_csv(K / 'assignment_65.csv', index=False)
ids = sorted(v3a.index)
pd.DataFrame(dict(coreid=ids, v3_group_id=[int(g3[i]) for i in ids], split=[s811[i] for i in ids], KH_Label_binary=[int(lab[i]) for i in ids],
                  added=[i in add for i in ids])).to_csv(K / 'split_8_1_1/split_assignment.csv', index=False)
meta = dict(name='split_v2keep', note='paper assignment kept for the 2,609 common structures; 65 added by v3 group mates or class-balanced (instruction 17)',
            n_structures=len(ids), source_811='MEFNet_package/data/splits/legacy/split_assignment_old.csv',
            source_cv5='MEFNet_package/data/splits/group/split_fold{k}.json', added_rule_file='split_v2keep/assignment_65.csv')
json.dump(dict(meta, ratio='8:1:1', counts={s: sum(v == s for v in s811.values()) for s in SPL},
               **{s: sorted(i for i in ids if s811[i] == s) for s in SPL}), open(K / 'split_8_1_1/split.json', 'w'), indent=1)
for k in FOLDS:
    json.dump(dict(meta, fold=k, n_folds=5, ratio='70:10:20 (paper folds kept)', counts={s: sum(v == s for v in cvk[k].values()) for s in SPL},
                   **{s: sorted(i for i in ids if cvk[k][i] == s) for s in SPL}), open(K / f'cv5_folds/split_fold{k}.json', 'w'), indent=1)

# ---- v3 vs split_v2keep table: sizes, class ratio, leakage
def leak(assign, grp, ids_):  # groups present in train and in test (and val/test); [all, involving an added structure]
    t = pd.DataFrame(dict(g=[grp[i] for i in ids_], s=[assign[i] for i in ids_], a=[i in add for i in ids_]))
    r = t.groupby('g').agg(s=('s', lambda x: set(x)), a=('a', 'any'))
    tt = [({'train', 'test'} <= x) for x in r.s]; vt = [({'val', 'test'} <= x) for x in r.s]
    return f'{sum(tt)} ({sum(a for a, b in zip(r.a, tt) if b)})', f'{sum(vt)} ({sum(a for a, b in zip(r.a, vt) if b)})', None


GR = {'v3 group (2,674)': (g3.to_dict(), ids), 'paper CrystalNets group (2,609 common)': (cn.to_dict(), C),
      'paper legacy group (2,609 common)': (leg.group_id.to_dict(), C)}
T = []
for name, asg in [('v3', {'8:1:1': v3a.split.to_dict(), **{f'cv5 fold{k}': vcv[k] for k in FOLDS}}),
                  ('split_v2keep', {'8:1:1': s811, **{f'cv5 fold{k}': cvk[k] for k in FOLDS}})]:
    for part, a in asg.items():
        row = dict(split_set=name, part=part)
        for s in SPL:
            m = [i for i in ids if a[i] == s]; row[f'n_{s}'] = len(m); row[f'pos_{s}'] = round(float(np.mean([lab[i] for i in m])), 4)
        for gname, (gmap, gids) in GR.items():
            tt, vt, tv = leak(a, gmap, gids); row[f'leak train-test groups, {gname}'] = tt; row[f'leak val-test groups, {gname}'] = vt
        T.append(row)
T = pd.DataFrame(T); T.to_csv(O / 'b4_split_compare.csv', index=False)
(O / 'b4_split_compare.md').write_text('Leak columns: number of groups with members in both sets (in brackets: of them, groups that contain an added structure). '
  'Paper CrystalNets / legacy groups exist for the 2,609 common structures only.\n\n' + T.to_markdown(index=False) + '\n')

# ---- withOMS
w3 = set(pd.read_csv(B / 'splits/withOMS/split_8_1_1/split_assignment.csv').coreid)
w2 = set(pd.read_csv(P / 'dataset/ASR_data_without_error_unlabeled.csv').coreid)
wn = sorted(w3 - w2); pd.DataFrame(dict(coreid=wn, in_noOMS_added65=[i in add for i in wn])).to_csv(S / 'lists/withOMS_v3_not_in_paper.csv', index=False)
out = dict(inputs_present=inp, inputs_missing=inp_missing, compare=cmp,
           added65=dict(with_common_v3_group_mate=int((A.n_common_mates > 0).sum()), singleton_or_new_group=int((A.n_common_mates == 0).sum()),
                        key_coverage=A.key_coverage.value_counts().to_dict(),
                        mates_span_several_crystalnets_groups=int((A.crystalnets_groups_of_mates.str.count(r'\|') > 0).sum())),
           v2keep_rules=H.rule.value_counts().to_dict(), v2keep_conflicts=dict(s811=int(H.conflict_811.sum()), testfold=int(H.conflict_testfold.sum())),
           withOMS=dict(n_v3=len(w3), n_paper=len(w2), n_v3_not_in_paper=len(wn), n_paper_not_in_v3=len(w2 - w3),
                        of_which_noOMS_added65=int(sum(i in add for i in wn))))
json.dump(out, open(O / 'b4_summary.json', 'w'), indent=1, default=str)
A.to_csv(O / 'b4_added65_groups.csv', index=False)
print(json.dumps({k: v for k, v in out.items() if k != 'inputs_missing'}, indent=1, default=str)); print(T.to_string(index=False))
