#!/usr/bin/env python3
"""Prepare a figbuild/ folder with the figure scripts and their inputs for run_figures.py.

  python -I prep_figure_inputs.py <analysis root> <figbuild dir> <cache dir>

figbuild/ = scripts/ (copy of paper/figure_scripts) + data/:
  * data/dataset/     fig_data_slim.csv and fig1_data.csv of the 2,674 structures (labels data/labels_v3.csv, K_H
                      data/target_v3.csv, descriptors, metals and topologies from the CoRE MOF 2024 table in data/dataset_v3)
  * data/splits/      duplicate groups (data/groups/groups_2676) and the 5 group splits (data/splits/split_v2keep_cn)
  * data/umap_coordinates.csv  UMAP of the descriptors (paper/figure_scripts/umap_descriptors.py; computed once and
                      cached in <cache>/umap/, keyed by the input files)
  * data/irmof1/      IRMOF-1 grids from make_irmof1_grid.py (cached in <cache>)
  * analysis results  from <analysis root>/main_comparison/analysis
  * s9_input/         test predictions of every run, one test_predictions.csv per run, with y_pred_proba = score + 3.5 so
                      that the rule 'p >= 0.5' of fig_roc_threshold.py equals 'predicted log10 K_H >= -3' (a constant
                      shift: ROC curves and AUC are unchanged)
A missing input is reported and skipped; the figure that needs it is then listed as failed in figure_status.csv."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents if (p / '.cmonet_root').exists()))
DATA = ROOT / 'data'
HERE = Path(__file__).resolve().parent; FINAL = HERE.parent
AR, FB, CACHE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
AN = AR / 'main_comparison/analysis'
if FB.exists():
    shutil.rmtree(FB)
(FB / 'data/dataset').mkdir(parents=True); (FB / 'data/splits/group').mkdir(parents=True); (FB / 'figures').mkdir()
shutil.copytree(FINAL / 'figure_scripts', FB / 'scripts')
D = FB / 'data'; missing = []

# --- data set (2,674 structures)
lab = pd.read_csv(DATA / 'labels_v3.csv').rename(columns={'mof_id': 'coreid', 'label': 'KH_Label'})
t = pd.read_csv(DATA / 'target_v3.csv')
tab = pd.read_csv(DATA / 'dataset_v3/dataset/ASR_data_without_error_unlabeled_OMS.csv')
desc = ['LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']
d = lab.merge(t, on='coreid', validate='one_to_one').merge(tab[['coreid'] + desc], on='coreid', validate='one_to_one')
assert len(d) == 2674
d[['coreid', 'KH_Label', 'K_H(mmol/g) Pa)'] + desc].to_csv(D / 'dataset/fig_data_slim.csv', index=False)
f1 = lab.merge(tab, on='coreid', validate='one_to_one')
f1[['coreid', 'KH_Label'] + [c for c in tab.columns if c != 'coreid']].to_csv(D / 'dataset/fig1_data.csv', index=False)
g = pd.read_csv(DATA / 'groups/groups_2676/split_assignment_new.csv')
g = g[g.coreid.isin(d.coreid)]; assert len(g) == 2674
g.to_csv(D / 'splits/split_assignment_new.csv', index=False)
for k in range(5):
    shutil.copy(DATA / f'splits/split_v2keep_cn/cv5_folds/split_fold{k}.json', D / f'splits/group/split_fold{k}.json')

# --- UMAP of the descriptors (cached)
h = hashlib.sha256()   # key: the descriptor table, the groups and the split membership (not the split metadata)
for f in [D / 'dataset/fig_data_slim.csv', D / 'splits/split_assignment_new.csv']:
    h.update(f.read_bytes())
for f in sorted((D / 'splits/group').glob('*.json')):
    sp = json.loads(f.read_text())
    h.update(json.dumps({k: sp[k] for k in ('train', 'val', 'test')}, sort_keys=True).encode())
U = CACHE / 'umap' / h.hexdigest()[:16]
if not (U / 'figures/Figure1_umap_coordinates.csv').exists():
    if U.exists():
        shutil.rmtree(U)
    (U / 'code').mkdir(parents=True)
    for f in ('umap_descriptors.py', 'panel_font.py'):
        shutil.copy(FINAL / 'figure_scripts' / f, U / 'code' / f)
    env = dict(os.environ, FIG_DATA=str(D / 'dataset/fig_data_slim.csv'), SPLIT_DIR=str(D / 'splits'), CUDA_VISIBLE_DEVICES='',
               MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', NUMBA_NUM_THREADS='4')
    r = subprocess.run([sys.executable, '-I', 'code/umap_descriptors.py'],
                       cwd=U, env=env, capture_output=True, text=True)
    (U / 'stdout.txt').write_text(r.stdout + r.stderr)
    if not (U / 'figures/Figure1_umap_coordinates.csv').exists():   # the script writes the coordinates and stats before
        print('UMAP failed:', r.stderr[-2000:])                    # drawing its own Figure1.png, which needs Arial Bold
        missing.append('umap_coordinates.csv (UMAP script failed)')
if (U / 'figures/Figure1_umap_coordinates.csv').exists():
    shutil.copy(U / 'figures/Figure1_umap_coordinates.csv', D / 'umap_coordinates.csv')
    shutil.copy(U / 'figures/Figure1_umap_stats.json', FB / 'umap_stats.json')

# --- IRMOF-1 grid (independent of the runs; cached)
IR = CACHE / 'irmof1_grid.npz'
if not IR.exists():
    r = subprocess.run([sys.executable, '-I', str(HERE / 'make_irmof1_grid.py'), str(IR)], capture_output=True, text=True)
    (CACHE / 'irmof1_grid_stdout.txt').write_text(r.stdout + r.stderr)
if IR.exists():
    (D / 'irmof1').mkdir(); shutil.copy(IR, D / 'irmof1/irmof1_grid.npz')
    if (CACHE / 'irmof1_grid_fixed05.npz').exists():
        shutil.copy(CACHE / 'irmof1_grid_fixed05.npz', D / 'irmof1/irmof1_grid_fixed05.npz')
else:
    missing.append('irmof1/irmof1_grid.npz (make_irmof1_grid.py failed, see _cache/irmof1_grid_stdout.txt)')


# --- results of the runs
def need(p):
    if not Path(p).exists():
        missing.append(str(p)); return False
    return True


for f in ('nested_per_run.csv', 'confusion_counts.csv', 'leakage_material.json'):
    if need(AN / f):
        shutil.copy(AN / f, D / f)
if need(AN / 'nested_pred_hydrophilic_fraction.csv'):
    p = pd.read_csv(AN / 'nested_pred_hydrophilic_fraction.csv'); p.columns = ['model', 'min', 'max']
    p.to_csv(D / 'pred_hydrophilic_fraction.csv', index=False)
if need(AN / 'aggregate_cv/cv_common_runs.csv'):
    c = pd.read_csv(AN / 'aggregate_cv/cv_common_runs.csv')
    c = c[c.model.isin(['CMoNet (GCCA)', 'MOFormer'])][['model', 'fold', 'seed', 'roc_auc']].sort_values(['model', 'fold', 'seed'])
    c.to_csv(D / 'common_set_auc.csv', index=False, float_format='%.6f')
if need(AN / 'aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv'):
    u = pd.read_csv(AN / 'aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv')
    u[['model', 'fold', 'seed', 'accuracy_material', 'f1_weighted_material', 'roc_auc_material']].to_csv(
        D / 'ungrouped_material_runs.csv', index=False, float_format='%.6f')
if need(AN / 'split34_paired.csv'):
    s = pd.read_csv(AN / 'split34_paired.csv'); s = s[(s.set == 'material') & (s.metric == 'auc')]
    L = {'GCCA': 'CMoNet (GCCA)', 'CGCNN': 'CGCNN', 'PMT': 'PMTransformer', 'MOFormer': 'MOFormer'}
    pd.DataFrame(dict(model=s.A.str.split(' | ', regex=False).str[0].map(L), n_mof=s.n, split_mean_ungrouped=s.fold_mean_a,
                      split_mean_group=s.fold_mean_b, diff_split_mean=s.diff_fold, diff_pooled=s.diff_pooled, ci_lo=s.ci_lo,
                      ci_hi=s.ci_hi, p_boot=s.p_boot)).to_csv(D / 'leakage_pooled_auc.csv', index=False)

# --- ROC-curve input (score shifted by +3.5, see above)
P13 = AR / 'predictions/predictions_group_cv.csv'
if need(P13):
    P = pd.read_csv(P13); shutil.copy(P13, FB / 's9_predictions.csv')
    MODELS = {'CMoNet (GCCA)': 'gcca', 'PMTransformer': 'pmt', 'CGCNN': 'cgcnn', 'MOFormer': 'moformer'}
    S9 = FB / 's9_input'; args = []
    for m, tag in MODELS.items():
        x = P[P.model == m]
        if x.empty:
            missing.append(f'test predictions of {m}'); continue
        for (k, s), gg in x.groupby(['split', 'seed']):
            dd = S9 / tag / f'{tag}_f{k}_s{s}'; dd.mkdir(parents=True)
            gg.assign(y_pred=(gg.score >= -3).astype(int), y_pred_proba=gg.score + 3.5)[
                ['mof_id', 'group_id', 'y_true', 'y_pred', 'y_pred_proba']].to_csv(dd / 'test_predictions.csv', index=False)
        args.append(f'{m}=s9_input/{tag}/*/test_predictions.csv')
    (FB / 's9_models.json').write_text(json.dumps(args))
(FB / 'missing_inputs.txt').write_text('\n'.join(missing) + ('\n' if missing else ''))
print('figbuild ->', FB, '| missing inputs:', missing or 'none')
