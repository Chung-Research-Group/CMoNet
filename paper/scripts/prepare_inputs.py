#!/usr/bin/env python3
"""Assemble the inputs of the figure scripts in a build folder.

  python -I prepare_inputs.py <analysis root> <build dir> <cache dir>

Writes <build>/scripts/ (copy of paper/figure_scripts/) and <build>/data/:
  dataset/fig_data_slim.csv     K_H, label and six pore descriptors of the 2,674 structures (data/target.csv,
                                data/labels.csv, data/filtered/dataset/ASR_data_without_error_unlabeled_OMS.csv)
  dataset/fig1_data.csv         the CoRE MOF 2024 table of the 2,674 structures with their labels
  groups.csv                    duplicate groups (data/groups/groups.csv)
  splits/split_fold{k}.json     the five grouped splits
  umap_coordinates.csv          UMAP of the pore descriptors (umap_descriptors.py; cached in <cache>/umap/)
  irmof1_grid.npz               IRMOF-1 and its 0.5 A grid (make_irmof1_grid.py; cached in <cache>)
  grouped_cv_per_run.csv, confusion_counts.csv, pred_hydrophilic_fraction.csv, leakage_material.json
                                from <analysis>/main_results/main_comparison/
  common_set_auc.csv            ROC-AUC of CMoNet (GCCA) and MOFormer on the MOFs that MOFormer can process
  ungrouped_material_runs.csv   metrics of the runs of the ungrouped splits
  leakage_delta_ci.csv, leakage_lookup.csv   from <analysis>/leakage_and_duplicates/leakage/
  test_predictions.csv          test predictions of all runs of the grouped splits (<analysis>/main_results/predictions/)
Inputs that are missing are listed in <build>/missing_inputs.txt.
"""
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
HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
AR, B, CACHE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
MC = AR / 'main_results/main_comparison'
if B.exists():
    shutil.rmtree(B)
D = B / 'data'
(D / 'dataset').mkdir(parents=True)
(D / 'splits').mkdir()
(B / 'figures').mkdir()
shutil.copytree(PAPER / 'figure_scripts', B / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
missing = []


def need(p):
    """True if the file exists; otherwise record it as missing."""
    if not Path(p).exists():
        missing.append(str(p))
        return False
    return True


# --- data set (2,674 structures)
lab = pd.read_csv(DATA / 'labels.csv').rename(columns={'mof_id': 'coreid', 'label': 'KH_Label'})
t = pd.read_csv(DATA / 'target.csv')
tab = pd.read_csv(DATA / 'filtered/dataset/ASR_data_without_error_unlabeled_OMS.csv')
desc = ['LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']
d = lab.merge(t, on='coreid', validate='one_to_one').merge(tab[['coreid'] + desc], on='coreid', validate='one_to_one')
assert len(d) == 2674
d[['coreid', 'KH_Label', 'K_H(mmol/g) Pa)'] + desc].to_csv(D / 'dataset/fig_data_slim.csv', index=False)
f1 = lab.merge(tab, on='coreid', validate='one_to_one')
f1[['coreid', 'KH_Label'] + [c for c in tab.columns if c != 'coreid']].to_csv(D / 'dataset/fig1_data.csv', index=False)
g = pd.read_csv(DATA / 'groups/groups.csv')
g = g[g.coreid.isin(d.coreid)]
assert len(g) == 2674
g.to_csv(D / 'groups.csv', index=False)
for k in range(5):
    shutil.copy(DATA / f'splits/split_group/cv5_folds/split_fold{k}.json', D / f'splits/split_fold{k}.json')

# --- UMAP of the descriptors (cached; key: the descriptor table, the groups and the split membership)
h = hashlib.sha256()
for f in [D / 'dataset/fig_data_slim.csv', D / 'groups.csv']:
    h.update(f.read_bytes())
for f in sorted((D / 'splits').glob('*.json')):
    sp = json.loads(f.read_text())
    h.update(json.dumps({k: sp[k] for k in ('train', 'val', 'test')}, sort_keys=True).encode())
U = CACHE / 'umap' / h.hexdigest()[:16]
if not (U / 'umap_coordinates.csv').exists():
    if U.exists():
        shutil.rmtree(U)
    U.mkdir(parents=True)
    env = dict(os.environ, FIG_DATA=str(D / 'dataset/fig_data_slim.csv'), GROUPS=str(D / 'groups.csv'),
               SPLIT_DIR=str(D / 'splits'), OUT_DIR=str(U), CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', NUMBA_NUM_THREADS='4')
    r = subprocess.run([sys.executable, '-I', str(B / 'scripts/umap_descriptors.py')], cwd=B, env=env,
                       capture_output=True, text=True)
    (U / 'stdout.txt').write_text(r.stdout + r.stderr)
if need(U / 'umap_coordinates.csv'):
    shutil.copy(U / 'umap_coordinates.csv', D / 'umap_coordinates.csv')
    shutil.copy(U / 'umap_stats.json', D / 'umap_stats.json')

# --- IRMOF-1 grid (cached)
IR = CACHE / 'irmof1_grid.npz'
if not IR.exists():
    subprocess.run([sys.executable, '-I', str(HERE / 'make_irmof1_grid.py'), str(IR)], check=False)
if need(IR):
    shutil.copy(IR, D / 'irmof1_grid.npz')

# --- results of the runs
for f in ('confusion_counts.csv', 'pred_hydrophilic_fraction.csv', 'leakage_material.json'):
    if need(MC / f):
        shutil.copy(MC / f, D / f)
if need(MC / 'per_run.csv'):
    shutil.copy(MC / 'per_run.csv', D / 'grouped_cv_per_run.csv')
if need(MC / 'common_set_runs.csv'):
    c = pd.read_csv(MC / 'common_set_runs.csv')
    c = c[c.model.isin(['CMoNet (GCCA)', 'MOFormer'])][['model', 'fold', 'seed', 'roc_auc']].sort_values(['model', 'fold', 'seed'])
    c.to_csv(D / 'common_set_auc.csv', index=False, float_format='%.6f')
if need(MC / 'ungrouped/material_runs.csv'):
    u = pd.read_csv(MC / 'ungrouped/material_runs.csv')
    u[['model', 'fold', 'seed', 'accuracy_material', 'f1_weighted_material', 'roc_auc_material']].to_csv(
        D / 'ungrouped_material_runs.csv', index=False, float_format='%.6f')
if need(AR / 'leakage_and_duplicates/leakage/fig4_delta_ci.csv'):
    shutil.copy(AR / 'leakage_and_duplicates/leakage/fig4_delta_ci.csv', D / 'leakage_delta_ci.csv')
if need(AR / 'leakage_and_duplicates/leakage/lookup_vs_models.csv'):
    shutil.copy(AR / 'leakage_and_duplicates/leakage/lookup_vs_models.csv', D / 'leakage_lookup.csv')
if need(AR / 'main_results/predictions/predictions_group_cv.csv'):
    shutil.copy(AR / 'main_results/predictions/predictions_group_cv.csv', D / 'test_predictions.csv')

(B / 'missing_inputs.txt').write_text('\n'.join(missing) + ('\n' if missing else ''))
print('build folder ->', B, '| missing inputs:', missing or 'none')
