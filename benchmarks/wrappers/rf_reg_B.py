#!/usr/bin/env python3
"""Stage B Descriptor RF regression (CPU). Paper procedure (pi_v2/scripts/descriptor_baseline.py = R38 Table 1 row and
R49 time-split row in results_revision_v3/R49_time_split/r49_analyze.py) adapted to log10 K_H regression:
  features (unchanged): six Zeo++ descriptors (LCD, PLD, density, ASA m2/g, PV cm3/g, VF), metal one-hot (25 most common
    metals + Ln/Y/Sc flag), element counts in the MOFid-v1 linker SMILES (12 patterns + 'none' flag), topology one-hot
    (15 most common SingleNodes nets); source: the v3 bundle CoRE ASR table
    stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv (it holds all 2,674; identical to
    MEFNet_package fig1_data.csv on the 2,609 common for every column used). The top-25 / top-15 lists are counted on the
    2,674 stage B structures (paper: on its 2,611).
  model: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features='sqrt') - the paper classifier's
    settings; max_features='sqrt' is set explicitly because it was the classifier default (the regressor default is 1.0).
    No tuning (the paper did none). Trained on train+val structures (as the paper), target raw log10 K_H
    (stageB/data/target_v3.csv).
  sample_weight: group weight 1/n per (CrystalNets group, label) unit of train+val (regA_common.group_weights, groups_2676)
    - the paper used group weight x class weight; the class weight is dropped as for every stage B regression model.
  seeds 22/32/42 (paper RF: random_state 0/1/2). Score = predicted log10 K_H; hydrophilic if >= -3; metrics
  regA_common.evaluate_frame (material = (group_id, label), mean prediction).
Splits: group cv5 stageB_input/split_v2keep_cn/cv5_folds/split_fold{k}.json -> stageB/runs/rf/rf_f{k}_s{s};
  time stageB_input/split_other/time/split_time.json -> stageB/runs/time_bench/rf/rf_time_s{s}.
Output per run: test_predictions.csv, results.json; stageB/rf/{descriptor_features_2674.csv, rf_runs.csv}.
Existing run folders are never overwritten (the run is skipped). Usage: CUDA_VISIBLE_DEVICES= rf_reg_B.py"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import sklearn
sys.path.insert(0, str(legacy('revision/stageB/code')))
from regA_common import load_target, group_weights, evaluate_frame   # noqa: E402

ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
ASR = I / 'mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
SEEDS = (22, 32, 42); NJ = 8
HP = dict(n_estimators=500, min_samples_leaf=2, max_features='sqrt')

lab = pd.read_csv(B / 'data/labels_v3.csv'); lab = dict(zip(lab.mof_id, lab.label.astype(int)))
TG = load_target(B / 'data/target_v3.csv')
g = pd.read_csv(GRP, usecols=['coreid', 'group_id']); groups = dict(zip(g.coreid, g.group_id))
a = pd.read_csv(ASR); assert not a.coreid.duplicated().any()
m = a[a.coreid.isin(lab)].reset_index(drop=True); assert len(m) == len(lab) == 2674
assert all((TG[i] > -3) == bool(lab[i]) for i in m.coreid)
assert set(m.coreid) <= set(groups)

# ---------------- features (paper code, unchanged apart from the input table)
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
for k, p in pats.items():
    X['L_' + k] = smi.apply(lambda t: len(re.findall(p, t)))
X['L_none'] = (smi == '').astype(int)
topo = m['topology(SingleNodes)'].fillna('unk')
for t in topo.value_counts().index[:15]:
    X['T_' + t] = (topo == t).astype(int)
assert not X.isna().any().any(), X.columns[X.isna().any()].tolist()
(B / 'rf').mkdir(exist_ok=True)
X.assign(coreid=m.coreid.values)[['coreid'] + list(X.columns)].to_csv(B / 'rf/descriptor_features_2674.csv', index=False)
ids = m.coreid.values; y = np.array([TG[i] for i in ids]); yb = np.array([lab[i] for i in ids])

JOBS = [(f'rf_f{k}', 'group_cv5', k, I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json', B / 'runs/rf') for k in range(5)]
JOBS.append(('rf_time', 'time', None, I / 'split_other/time/split_time.json', B / 'runs/time_bench/rf'))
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
            r = dict(run_name=run, model='Descriptor RF regression', split=split, fold=k, seed=s, split_file=str(sf),
                     **{kk: round(v, 6) if isinstance(v, float) else v for kk, v in res.items()},
                     n_train=int(tr.sum()), n_features=int(X.shape[1]), hyperparameters=HP,
                     sample_weight='1/n per (CrystalNets group, label) unit of train+val; no class weight',
                     target='log10 K_H (stageB/data/target_v3.csv), raw', features=str(B / 'rf/descriptor_features_2674.csv'),
                     sklearn_version=sklearn.__version__)
            (out / 'results.json').write_text(json.dumps(r, indent=2))
        rows.append({x: r[x] for x in ('run_name', 'split', 'fold', 'seed', 'n_materials', 'n_structures', 'auc_material',
                                       'accuracy_material', 'mcc_material', 'recall_hydrophilic_material',
                                       'recall_hydrophobic_material', 'mae_material', 'rmse_material', 'r2_material',
                                       'spearman_material', 'auc_structure')})
        print(run, f"AUC_mat {r['auc_material']:.4f}  MAE_mat {r['mae_material']:.4f}  n_mat {r['n_materials']}", flush=True)
R = pd.DataFrame(rows); R.to_csv(B / 'rf/rf_runs.csv', index=False)
print(R.groupby('split')[['auc_material', 'accuracy_material', 'mcc_material', 'mae_material', 'spearman_material']].agg(['mean', 'std']).round(4).T)
