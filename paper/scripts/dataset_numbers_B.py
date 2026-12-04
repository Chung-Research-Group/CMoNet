#!/usr/bin/env python3
"""Dataset numbers quoted in rev2 (Sections 2.1, 2.2, 2.3, 2.5, 3.1, Figure 1 / S2 captions), recomputed with ONE code
path for (a) the paper data set (MEFNet_package, 2,611; used only to check that each rule reproduces the rev2 value) and
(b) the stage B v3 noOMS data set (2,674; labels/target of stageB/data, CrystalNets groups_2676 restricted to the 2,674,
group cv5 folds split_v2keep_cn, v3 bundle tables).

  python -I dataset_numbers_B.py <out csv>

Output: key, paper (recomputed), stageB, rule. Values are raw numbers; formatting is done by make_comparison.py.
Nothing here depends on trained models."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = legacy(''); PKG = ROOT / 'MEFNet_package'; REV = ROOT / 'revision'
B, I = REV / 'stageB', REV / 'stageB_input'; V3 = I / 'mefnet_v3_stageB_20261125'
OUT = Path(sys.argv[1])


def load_paper():
    d = pd.read_csv(PKG / 'data/dataset/fig_data_slim.csv')
    f1 = pd.read_csv(PKG / 'data/dataset/fig1_data.csv')
    g = pd.read_csv(PKG / 'data/splits/split_assignment_new.csv')
    folds = [json.load(open(PKG / f'data/splits/group/split_fold{k}.json')) for k in range(5)]
    lab = pd.read_csv(PKG / 'data/dataset/ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Has OMS', 'KH_Label_binary'])
    casc = pd.read_csv(PKG / 'data/dataset/filter_summary.csv')
    mof = f1[['coreid', 'mofid-v1']]
    tab = f1
    return dict(d=d, g=g, folds=folds, lab=lab, casc=casc, mofid=mof, tab=tab, grids=None,
                moformer=None)


def load_stageB():
    lab = pd.read_csv(B / 'data/labels_v3.csv').rename(columns={'mof_id': 'coreid', 'label': 'KH_Label'})
    t = pd.read_csv(B / 'data/target_v3.csv')
    tab = pd.read_csv(V3 / 'dataset/ASR_data_without_error_unlabeled_OMS.csv')
    d = lab.merge(t, on='coreid', validate='one_to_one').merge(
        tab[['coreid', 'LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']], on='coreid', validate='one_to_one')
    g = pd.read_csv(I / 'grouping_cn/groups_2676/split_assignment_new.csv')
    g = g[g.coreid.isin(d.coreid)].reset_index(drop=True)
    folds = [json.load(open(I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json')) for k in range(5)]
    labc = pd.read_csv(V3 / 'dataset/ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Has OMS', 'KH_Label_binary'])
    casc = pd.read_csv(V3 / 'dataset/filter_summary.csv')
    mof = pd.read_csv(V3 / 'mofid/mofid_v3_noOMS.csv')[['coreid', 'mofid-v1']]
    return dict(d=d, g=g, folds=folds, lab=labc, casc=casc, mofid=mof, tab=tab, grids=I / 'grids_v3_all',
                moformer=B / 'data/moformer')


def numbers(S):
    d, g, folds = S['d'], S['g'], S['folds']
    out = {}
    lk = np.log10(d['K_H(mmol/g) Pa)'].astype(float).values); y = d.KH_Label.values
    n = len(d); out['n_structures'] = n
    out['n_hydrophobic'], out['n_hydrophilic'] = int((y == 0).sum()), int((y == 1).sum())
    out['majority_share_structures_pct'] = 100 * (y == 0).mean()
    out['near_05_n'] = int((np.abs(lk + 3) <= 0.5).sum()); out['near_05_pct'] = 100 * out['near_05_n'] / n
    out['near_10_pct'] = 100 * (np.abs(lk + 3) <= 1.0).mean()
    c = S['casc'].set_index('item')['remaining']
    cas = S['casc'][S['casc'].stage == 'cascade'].reset_index(drop=True)
    out['n_ASR'] = float(cas.remaining.iloc[0]); out['n_CR'] = float(cas.remaining.iloc[1])
    out['n_unlabeled_removed'] = float(cas.removed.iloc[2]); out['n_labeled_CR'] = float(cas.remaining.iloc[2])
    out['n_OMS_removed'] = float(cas.removed.iloc[3])
    L = S['lab']; oms = L['Has OMS'].astype(str).str.lower().isin(['yes', 'true', '1'])
    l1 = L.KH_Label_binary == 1
    out['oms_removed_hydrophilic_pct'] = 100 * (oms & l1).sum() / l1.sum()
    out['oms_removed_hydrophobic_pct'] = 100 * (oms & ~l1).sum() / (~l1).sum()
    out['hydrophilic_share_labeled_pct'] = 100 * l1.mean(); out['hydrophilic_share_final_pct'] = 100 * (y == 1).mean()
    # groups
    m = g[['coreid', 'group_id', 'key_coverage', 'topology_sn']].merge(d[['coreid', 'KH_Label']], on='coreid')
    m['lk'] = m.coreid.map(dict(zip(d.coreid, lk)))
    gs = m.groupby('group_id').agg(size=('coreid', 'size'), n1=('KH_Label', 'sum'))
    gs['n0'] = gs['size'] - gs['n1']
    out['n_groups'] = len(gs); out['single_group_pct'] = 100 * (gs['size'] == 1).mean()
    out['n_single_groups'] = int((gs['size'] == 1).sum()); out['n_multi_groups'] = int((gs['size'] > 1).sum())
    top = gs['size'].sort_values(ascending=False).values; out['largest_group'] = int(top[0]); out['second_group'] = int(top[1])
    mixed = gs[(gs.n0 > 0) & (gs.n1 > 0)]
    out['n_mixed_groups'] = len(mixed); out['n_structures_mixed'] = int(mixed['size'].sum())
    out['n_tie_groups'] = int((mixed.n0 == mixed.n1).sum())
    # minority within 0.5 log units: rule A = non-tie groups whose minority structures are all within 0.5;
    # rule B = as A, plus tie groups whose structures are all within 0.5
    cntA = cntB = 0
    for gid, r in mixed.iterrows():
        s = m[m.group_id == gid]
        if r.n0 != r.n1:
            minor = 1 if r.n1 < r.n0 else 0
            ok = (np.abs(s[s.KH_Label == minor].lk + 3) <= 0.5).all(); cntA += ok; cntB += ok
        else:
            cntB += (np.abs(s.lk + 3) <= 0.5).all()
    out['mixed_minority_within05_ruleA'] = cntA; out['mixed_minority_within05_ruleB'] = cntB
    out['mixed_rest_ruleA'] = len(mixed) - cntA; out['mixed_rest_ruleB'] = len(mixed) - cntB
    # same-label pairs and leave-one-out group mean
    mm = m[m.group_id.isin(gs.index[gs['size'] > 1])]
    same = tot = 0
    for _, s in mm.groupby('group_id'):
        k1 = s.KH_Label.sum(); k = len(s)
        same += k1 * (k1 - 1) / 2 + (k - k1) * (k - k1 - 1) / 2; tot += k * (k - 1) / 2
    out['same_label_pair_pct'] = 100 * same / tot; out['n_structures_multi'] = len(mm)
    sm = mm.groupby('group_id').lk.transform('sum'); cn = mm.groupby('group_id').lk.transform('size')
    out['loo_group_mean_auc'] = roc_auc_score(mm.KH_Label, (sm - mm.lk) / (cn - 1))
    # topology / MOFid
    out['topology_rcsr'] = int((~m.topology_sn.astype(str).str.startswith('genome')).sum())
    out['topology_genome'] = int(m.topology_sn.astype(str).str.startswith('genome').sum())
    out['no_mofid_formula_key'] = int((m.key_coverage == 'formula').sum())
    mf = S['mofid'].set_index('coreid')['mofid-v1'].reindex(d.coreid)
    topo = mf.astype(str).str.extract(r'MOFid-v1\.([^.;]*)')[0]
    unk = topo.isna() | topo.str.upper().isin(['UNKNOWN', 'ERROR', 'NA', 'NAN', 'NONE', 'MISMATCH', 'UNSTABLE'])
    out['mofid_topology_unknown'] = int(unk.sum()); out['mofid_topology_unknown_pct'] = 100 * unk.mean()
    # split sizes
    for part in ('train', 'val', 'test'):
        out[f'split_{part}_mean'] = float(np.mean([len(f[part]) for f in folds]))
    # cell volume from density and mass (V = natoms * average atomic mass / (rho * N_A))
    T = S['tab'].set_index('coreid').reindex(d.coreid)
    if {'natoms', 'average_atomic_mass'} <= set(T.columns):
        V = T.natoms * T.average_atomic_mass / (T['Density (g/cm3)'] * 0.60221408)
        out['cell_volume_min'], out['cell_volume_max'] = float(V.min()), float(V.max())
    out['zero_asa_n'] = int((d['ASA (m2/g)'] == 0).sum())
    # cells narrower than 12 A (perpendicular width) from the stored grid lattices
    if S['grids'] is not None:
        w = []
        for c in d.coreid:
            try:
                Lm = np.load(S['grids'] / f'{c}.npz')['lattice']
            except Exception:
                continue
            Vc = abs(np.linalg.det(Lm))
            w.append(min(Vc / np.linalg.norm(np.cross(Lm[(i + 1) % 3], Lm[(i + 2) % 3])) for i in range(3)))
        w = np.array(w); out['cells_narrower_12A_pct'] = 100 * (w < 12).mean(); out['n_lattices'] = len(w)
    if S['moformer'] is not None:
        sz = {p: [] for p in ('train', 'val', 'test')}; allc = set()
        for k in range(5):
            im = pd.read_csv(S['moformer'] / f'fold{k}/id_map.csv')
            for p in sz:
                sz[p].append(int((im.split == p).sum()))
            allc |= set(im.coreid)
        out['moformer_structures'] = len(allc); out['moformer_structures_pct'] = 100 * len(allc) / n
        for p in sz:
            out[f'moformer_{p}_mean'] = float(np.mean(sz[p]))
    return out


if __name__ == '__main__':
    P, Q = numbers(load_paper()), numbers(load_stageB())
    keys = list(dict.fromkeys(list(Q) + list(P)))
    df = pd.DataFrame(dict(key=keys, paper=[P.get(k) for k in keys], stageB=[Q.get(k) for k in keys]))
    OUT.parent.mkdir(parents=True, exist_ok=True); df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
