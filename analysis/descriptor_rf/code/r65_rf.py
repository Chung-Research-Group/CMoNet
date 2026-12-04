#!/usr/bin/env python3
"""Instruction 33 item 1 (R65): Descriptor RF with the 'unknown' MOFid fix, + PACMAN or EQeq charge statistics.
Features: stageB/code/rf_reg_B.py feature code copied unchanged, except (a): for structures whose mofid-v1 is 'unknown'
the 12 linker element-count features L_* (counted on the string 'unknown' before) are set to 0. L_none keeps its rf_reg_B
definition (SMILES part empty; 0 for 'unknown'). Check: the unfixed rebuild equals stageB/rf/descriptor_features_2674.csv.
Charge statistics over all atoms of the cell (graph npz 'charges'):
  PACMAN: stageB/data/graphs_v3_all (instruction 31: mean, var (ddof 0), max, min, fraction |q| > 0.5 e)
  EQeq  : stageB/data/graphs_eqeq_all (R48 EQeq charges; var, max, min, fraction |q| > 0.5 e, as instructed)
Model / training / evaluation as rf_reg_B.py: RandomForestRegressor(500, min_samples_leaf=2, max_features='sqrt'),
train+val, group weight 1/n per (CN group, label), no class weight, seeds 22/32/42, split_v2keep_cn cv5, evaluate_frame.
Runs -> r65/runs/<model>/<model>_f{k}_s{s}/ (model = rf, rf_pacman, rf_eqeq)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestRegressor
REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
sys.path.insert(0, str(B / 'code'))
from regA_common import load_target, group_weights, evaluate_frame   # noqa: E402
O = legacy('revision/stageB_final_gcca/instr33') / 'r65'
ASR = I / 'mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
SEEDS = (22, 32, 42); HP = dict(n_estimators=500, min_samples_leaf=2, max_features='sqrt')
lab = pd.read_csv(B / 'data/labels_v3.csv'); lab = dict(zip(lab.mof_id, lab.label.astype(int)))
TG = load_target(B / 'data/target_v3.csv')
g = pd.read_csv(GRP, usecols=['coreid', 'group_id']); groups = dict(zip(g.coreid, g.group_id))
a = pd.read_csv(ASR); m = a[a.coreid.isin(lab)].reset_index(drop=True); assert len(m) == 2674


def features(fix):
    geo = ['LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']
    X = m[geo].copy()
    metals = m['Metal Types'].fillna('').str.split(',').apply(lambda l: [x.strip() for x in l if x.strip()])
    for mt in pd.Series([x for l in metals for x in l]).value_counts().index[:25]:
        X['M_' + mt] = metals.apply(lambda l: int(mt in l))
    LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
    X['M_LnYSc'] = metals.apply(lambda l: int(any(x in LN for x in l)))
    smi = m['mofid-v1'].fillna('').str.split(' ').str[0]
    unk = (m['mofid-v1'].fillna('').str.strip() == 'unknown').values
    pats = {'N': r'N|n', 'O': r'O|o', 'S': r'S(?!i|c|n|r|b|m)|s', 'F': r'F(?!e)', 'Cl': r'Cl', 'Br': r'Br',
            'Oneg': r'\[O-\]', 'OH': r'\[OH\]', 'NH': r'\[nH\]|\[NH', 'arom_n': r'n', 'C': r'C(?!l|o|u|d|e|r|s|a)|c', 'frag': r'\.'}
    for k, p in pats.items():
        X['L_' + k] = smi.apply(lambda t: len(re.findall(p, t)))
        if fix:
            X.loc[unk, 'L_' + k] = 0
    X['L_none'] = (smi == '').astype(int)
    topo = m['topology(SingleNodes)'].fillna('unk')
    for t in topo.value_counts().index[:15]:
        X['T_' + t] = (topo == t).astype(int)
    return X, unk


X0, unk = features(False); X1, _ = features(True)
F0 = pd.read_csv(B / 'rf/descriptor_features_2674.csv')
assert (F0.coreid.values == m.coreid.values).all() and np.allclose(F0.drop(columns='coreid').values, X0.values), 'unfixed rebuild differs'
chg_cols = [c for c in X1.columns if c.startswith('L_') and c != 'L_none']
changed = (X0[chg_cols] != X1[chg_cols]).any(axis=1)
info = dict(n_unknown_mofid_v1=int(unk.sum()), n_rows_changed=int(changed.sum()),
            unknown_string_counts_before=X0.loc[unk, chg_cols].iloc[0].to_dict())
(O / 'fix_info.json').write_text(json.dumps(info, indent=1)); print(info)
X1.assign(coreid=m.coreid.values)[['coreid'] + list(X1.columns)].to_csv(O / 'descriptor_features_2674_fixed.csv', index=False)


def qstats(d, mean):
    rows = []
    for cid in m.coreid:
        q = np.load(B / f'data/{d}/{cid}.npz')['charges'].astype(float)
        r = dict(q_var=q.var(), q_max=q.max(), q_min=q.min(), q_frac_abs_gt05=float((np.abs(q) > 0.5).mean()))
        rows.append(({'q_mean': q.mean()} if mean else {}) | r)
    return pd.DataFrame(rows)


QP = qstats('graphs_v3_all', True); QE = qstats('graphs_eqeq_all', False)
QP.assign(coreid=m.coreid.values).to_csv(O / 'charge_stats_pacman.csv', index=False)
QE.assign(coreid=m.coreid.values).to_csv(O / 'charge_stats_eqeq.csv', index=False)
MODELS = {'rf': X1, 'rf_pacman': pd.concat([X1, QP], axis=1), 'rf_eqeq': pd.concat([X1, QE], axis=1)}
ids = m.coreid.values; y = np.array([TG[i] for i in ids]); yb = np.array([lab[i] for i in ids])
for name, X in MODELS.items():
    assert not X.isna().any().any()
    for k in range(5):
        sf = I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json'; sp = json.loads(sf.read_text())
        trv = set(sp['train']) | set(sp['val']); tr = np.isin(ids, list(trv)); ts = np.isin(ids, sp['test'])
        gwd = group_weights(list(ids[tr]), list(yb[tr]), groups); gw = np.array([gwd[i] for i in ids[tr]])
        for s in SEEDS:
            run = f'{name}_f{k}_s{s}'; out = O / 'runs' / name / run
            if out.exists():
                continue
            rf = RandomForestRegressor(**HP, n_jobs=16, random_state=s).fit(X.values[tr], y[tr], sample_weight=gw)
            res, d = evaluate_frame(ids[ts], yb[ts], rf.predict(X.values[ts]), groups, TG)
            out.mkdir(parents=True); d.to_csv(out / 'test_predictions.csv', index=False)
            r = dict(run_name=run, model=name, fold=k, seed=s, split_file=str(sf), n_features=int(X.shape[1]), hyperparameters=HP,
                     **{kk: round(v, 6) if isinstance(v, float) else v for kk, v in res.items()},
                     feature_importance_charge={c: round(float(v), 6) for c, v in zip(X.columns, rf.feature_importances_) if c.startswith('q_')},
                     sklearn_version=sklearn.__version__)
            (out / 'results.json').write_text(json.dumps(r, indent=2)); print(run, r['auc_material'], flush=True)
