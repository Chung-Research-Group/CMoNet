#!/usr/bin/env python3
"""Descriptor random forest (benchmark): regression of log10 K_H from geometric, chemical and topological descriptors.

Features: six Zeo++ descriptors (LCD, PLD, density, ASA in m2/g, PV in cm3/g, VF), one-hot metal (25 most common metals
and an Ln/Y/Sc flag), element counts in the MOFid-v1 linker SMILES (12 patterns and a 'none' flag) and one-hot topology
(15 most common CrystalNets SingleNodes nets), from the CoRE MOF 2024 table data/filtered/dataset.
Model: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features='sqrt'), trained on the training and
validation structures of each split, sample weight 1/n per (duplicate group, class) unit, seeds 22, 32, 42; no tuning.
Score = predicted log10 K_H; hydrophilic when >= -3; metrics at the material level (regression_common.evaluate_frame).
Splits: the 5 group splits and the deposition-year split. Output per run: test_predictions.csv and results.json;
existing run folders are skipped.   Usage: python train_rf_reg.py
With --charge_stats pacman|eqeq (Table 1, "+ PACMAN / EQeq statistics"; grouped splits only): statistics of the partial
charges of all atoms of the cell are added to the 60 descriptors (PACMAN: mean, variance, max, min, fraction |q| > 0.5 e,
from the graphs data/inputs/graphs; EQeq: the same without the mean, from data/inputs/graphs_eqeq_all); runs in
results/runs/descriptor_rf/rf_<charges>/, statistics in analysis/main_results/descriptor_rf/charge_stats_<charges>.csv.
"""
import os as _os; from pathlib import Path as _P
ROOT = _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists()))  # repository root
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import sklearn
sys.path.insert(0, str(_P(__file__).resolve().parent))
from regression_common import load_target, group_weights, evaluate_frame   # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--charge_stats', choices=['none', 'pacman', 'eqeq'], default='none')
ARGS = ap.parse_args()
D = ROOT / 'data'; OUT = ROOT / 'results/runs/regression'; FEAT = ROOT / 'analysis/main_results/descriptor_rf'
ASR = D / 'filtered/dataset/ASR_data_without_error_unlabeled.csv'
GRP = D / 'groups/groups.csv'
SEEDS = (22, 32, 42); NJ = 8
HP = dict(n_estimators=500, min_samples_leaf=2, max_features='sqrt')

lab = pd.read_csv(D / 'labels.csv'); lab = dict(zip(lab.mof_id, lab.label.astype(int)))
TG = load_target(D / 'target.csv')
g = pd.read_csv(GRP, usecols=['coreid', 'group_id']); groups = dict(zip(g.coreid, g.group_id))
a = pd.read_csv(ASR); assert not a.coreid.duplicated().any()
m = a[a.coreid.isin(lab)].reset_index(drop=True); assert len(m) == len(lab) == 2674
assert all((TG[i] > -3) == bool(lab[i]) for i in m.coreid)
assert set(m.coreid) <= set(groups)

# --------------- features
geo = ['LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']
X = m[geo].copy()
metals = m['Metal Types'].fillna('').str.split(',').apply(lambda l: [x.strip() for x in l if x.strip()])
for mt in pd.Series([x for l in metals for x in l]).value_counts().index[:25]:
    X['M_' + mt] = metals.apply(lambda l: int(mt in l))
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
X['M_LnYSc'] = metals.apply(lambda l: int(any(x in LN for x in l)))
smi = m['mofid-v1'].fillna('').str.split(' ').str[0]
pats = {'N': r'N|n', 'O': r'O|o', 'S': r'S(?!i|c|n|r|b|m)|s', 'F': r'F(?!e)', 'Cl': r'Cl', 'Br': r'Br',
        'Oneg': r'\[O-\]', 'OH': r'\[OH\]', 'NH': r'\[nH\]|\[NH', 'arom_n': r'n', 'C': r'C(?!l|o|u|d|e|r|s|a)|c', 'frag': r'\.'}
cnt = smi.where(smi != 'unknown', '')   # MOFid-v1 'unknown' (no linker found): no linker counts
for k, p in pats.items():
    X['L_' + k] = cnt.apply(lambda t: len(re.findall(p, t)))
X['L_none'] = (smi == '').astype(int)
topo = m['topology(SingleNodes)'].fillna('unk')
for t in topo.value_counts().index[:15]:
    X['T_' + t] = (topo == t).astype(int)
assert not X.isna().any().any(), X.columns[X.isna().any()].tolist()
FEAT.mkdir(exist_ok=True)
X.assign(coreid=m.coreid.values)[['coreid'] + list(X.columns)].to_csv(FEAT / 'descriptor_features_2674.csv', index=False)
ids = m.coreid.values; y = np.array([TG[i] for i in ids]); yb = np.array([lab[i] for i in ids])
CH = ARGS.charge_stats
if CH != 'none':
    gdir = D / ('inputs/graphs' if CH == 'pacman' else 'inputs/graphs_eqeq_all')
    Q = []
    for cid in ids:
        q = np.load(gdir / f'{cid}.npz')['charges'].astype(float)
        Q.append(({'q_mean': q.mean()} if CH == 'pacman' else {}) | dict(q_var=q.var(), q_max=q.max(), q_min=q.min(),
                                                                         q_frac_abs_gt05=float((np.abs(q) > 0.5).mean())))
    Q = pd.DataFrame(Q)
    Q.assign(coreid=ids).to_csv(FEAT / f'charge_stats_{CH}.csv', index=False)
    X = pd.concat([X, Q], axis=1)

if CH == 'none':
    JOBS = [(f'rf_f{k}', 'group_cv5', k, D / f'splits/split_group/cv5_folds/split_fold{k}.json', OUT / 'rf') for k in range(5)]
    JOBS.append(('rf_time', 'time', None, D / 'splits/split_other/time/split_time.json', OUT / 'time_bench/rf'))
else:
    JOBS = [(f'rf_{CH}_f{k}', 'group_cv5', k, D / f'splits/split_group/cv5_folds/split_fold{k}.json',
             ROOT / f'results/runs/descriptor_rf/rf_{CH}') for k in range(5)]
rows = []
for pre, split, k, sf, rd in JOBS:
    sp = json.loads(sf.read_text()); trv = set(sp['train']) | set(sp['val']); te = set(sp['test'])
    tr = np.isin(ids, list(trv)); ts = np.isin(ids, list(te)); assert tr.sum() == len(trv) and ts.sum() == len(te)
    gwd = group_weights(list(ids[tr]), list(yb[tr]), groups); gw = np.array([gwd[i] for i in ids[tr]])
    for s in SEEDS:
        run = f'{pre}_s{s}'; out = rd / run
        if out.exists():
            print('exists, skipped:', out); r = json.loads((out / 'results.json').read_text())
        else:
            rf = RandomForestRegressor(**HP, n_jobs=NJ, random_state=s).fit(X.values[tr], y[tr], sample_weight=gw)
            res, d = evaluate_frame(ids[ts], yb[ts], rf.predict(X.values[ts]), groups, TG)
            out.mkdir(parents=True); d.to_csv(out / 'test_predictions.csv', index=False)
            r = dict(run_name=run, model='Descriptor RF regression' + ('' if CH == 'none' else f' + {CH} charge statistics'), split=split, fold=k, seed=s, split_file=str(sf),
                     **{kk: round(v, 6) if isinstance(v, float) else v for kk, v in res.items()},
                     n_train=int(tr.sum()), n_features=int(X.shape[1]), hyperparameters=HP,
                     sample_weight='1/n per (CrystalNets group, label) unit of train+val; no class weight',
                     target='log10 K_H (data/target.csv)', features=str(FEAT / 'descriptor_features_2674.csv'),
                     sklearn_version=sklearn.__version__)
            (out / 'results.json').write_text(json.dumps(r, indent=2))
        rows.append({x: r[x] for x in ('run_name', 'split', 'fold', 'seed', 'n_materials', 'n_structures', 'auc_material',
                                       'accuracy_material', 'mcc_material', 'recall_hydrophilic_material',
                                       'recall_hydrophobic_material', 'mae_material', 'rmse_material', 'r2_material',
                                       'spearman_material', 'auc_structure')})
        print(run, f"AUC_mat {r['auc_material']:.4f}  MAE_mat {r['mae_material']:.4f}  n_mat {r['n_materials']}", flush=True)
R = pd.DataFrame(rows)
if CH == 'none':
    R.to_csv(FEAT / 'rf_runs.csv', index=False)
print(R.groupby('split')[['auc_material', 'accuracy_material', 'mcc_material', 'mae_material', 'spearman_material']].agg(['mean', 'std']).round(4).T)
