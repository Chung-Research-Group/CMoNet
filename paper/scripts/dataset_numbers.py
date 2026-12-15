"""Numbers about the data set quoted in the paper (structure counts, class balance, filtering cascade,
duplicate groups, split sizes, cell widths).

  python -I dataset_numbers.py <out csv>

Reads data/ of this repository. The cell-width numbers need the electrostatic grids (data/inputs/grids, from
`bash download_data.sh --only inputs`) and are skipped when the grids are absent.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents if (p / '.cmonet_root').exists()))
D = ROOT / 'data'; F = D / 'filtered'
OUT = Path(sys.argv[1])


def load():
    """Data set, groups, splits, filtering summary and MOFid strings."""
    lab = pd.read_csv(D / 'labels.csv').rename(columns={'mof_id': 'coreid', 'label': 'KH_Label'})
    t = pd.read_csv(D / 'target.csv')
    tab = pd.read_csv(F / 'dataset/ASR_data_without_error_unlabeled_OMS.csv')
    d = lab.merge(t, on='coreid', validate='one_to_one').merge(
        tab[['coreid', 'LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']], on='coreid', validate='one_to_one')
    g = pd.read_csv(D / 'groups/groups.csv')
    g = g[g.coreid.isin(d.coreid)].reset_index(drop=True)
    folds = [json.load(open(D / f'splits/split_group/cv5_folds/split_fold{k}.json')) for k in range(5)]
    labc = pd.read_csv(F / 'dataset/ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Has OMS', 'KH_Label_binary'])
    casc = pd.read_csv(F / 'dataset/filter_summary.csv')
    mof = pd.read_csv(F / 'mofid.csv')[['coreid', 'mofid-v1']]
    grids = D / 'inputs/grids'
    mfm = D / 'inputs/bench/moformer'
    return dict(d=d, g=g, folds=folds, lab=labc, casc=casc, mofid=mof, tab=tab,
                grids=grids if grids.is_dir() else None, moformer=mfm if mfm.is_dir() else None)


def numbers(S):
    """The numbers about the data set quoted in the paper."""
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
    # groups with both labels whose labels differ only near the threshold (within 0.5 log units): groups with a majority
    # label whose minority structures all lie within 0.5, and groups with equal counts whose structures all lie within 0.5
    cntA = cntB = 0
    for gid, r in mixed.iterrows():
        s = m[m.group_id == gid]
        if r.n0 != r.n1:
            minor = 1 if r.n1 < r.n0 else 0
            ok = (np.abs(s[s.KH_Label == minor].lk + 3) <= 0.5).all(); cntA += ok; cntB += ok
        else:
            cntB += (np.abs(s.lk + 3) <= 0.5).all()
    out['mixed_majority_groups_minority_within05'] = cntA
    out['mixed_groups_only_near_threshold'] = cntB
    out['mixed_groups_other'] = len(mixed) - cntB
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
    Q = numbers(load())
    df = pd.DataFrame(dict(key=list(Q), value=list(Q.values())))
    OUT.parent.mkdir(parents=True, exist_ok=True); df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
