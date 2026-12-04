#!/usr/bin/env python3
"""Stage B copy of results_revision_v3/figures_v3/prep_figbuild.py (instruction 11), for the regression (log10 K_H) runs.

  python -I prep_figbuild_B.py <analysis root> <figbuild dir> <cache dir>

Builds <figbuild>/ = scripts/ (the rev2 figure scripts, CMoNet_JCIM_LaTeX_source_v2.zip scripts/, byte-identical to
revision/pi_v2/scripts) + data/.  Changes against the v3 prep_figbuild.py (data paths only):
  * analysis dir      = <analysis root>/main_comparison/analysis (stage B stats; score = predicted log10 K_H, class at -3)
  * data/dataset/     fig_data_slim.csv, fig1_data.csv of the v3 noOMS data set (2,674) instead of the package (2,611):
                      labels stageB/data/labels_v3.csv, K_H stageB/data/target_v3.csv, descriptors / metal / topology from
                      stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled_OMS.csv
  * data/splits/      split_assignment_new.csv = CrystalNets groups_2676 restricted to the 2,674 (as common_B.py);
                      group/split_fold{0-4}.json = stageB_input/split_v2keep_cn/cv5_folds (the stage B group cv5)
  * data/umap_coordinates.csv  recomputed for the 2,674 with the package script code/7_figures/fig1_kh_umap_cv5.py
                      (unchanged; FIG_DATA / SPLIT_DIR point at the stage B files; env ysh_fig with umap-learn; run once,
                      cached in <cache>/umap/ keyed by the input files)
  * data/irmof1/irmof1_grid.npz  from make_irmof1_grid.py (cached in <cache>)
  * s9_input/         R13 predictions_group_cv.csv written back to one test_predictions.csv per run (as make_s9.py), with
                      y_pred_proba := score + 3.5 so that the unchanged fig_roc_threshold.py rule 'p >= 0.5' is 'score >= -3'
                      (a shift: ROC curve, AUC and the means over structures / seeds are unchanged)
Run-dependent files are derived exactly as in the v3 prep_figbuild.py. A missing input is reported and skipped (the
figure that needs it then fails and is listed in figure_status.csv)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = legacy(''); REV = ROOT / 'revision'; PKG = ROOT / 'MEFNet_package'
B, I = REV / 'stageB', REV / 'stageB_input'; V3 = I / 'mefnet_v3_stageB_20261125'
HERE = legacy('revision/stageB_final_gcca/scripts'); FINAL = HERE.parent
AR, FB, CACHE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
AN = AR / 'main_comparison/analysis'
if FB.exists():
    shutil.rmtree(FB)
(FB / 'data/dataset').mkdir(parents=True); (FB / 'data/splits/group').mkdir(parents=True); (FB / 'figures').mkdir()
shutil.copytree(FINAL / '_rev2_src/scripts', FB / 'scripts')
D = FB / 'data'; missing = []

# ---- data set (v3 noOMS 2,674)
lab = pd.read_csv(B / 'data/labels_v3.csv').rename(columns={'mof_id': 'coreid', 'label': 'KH_Label'})
t = pd.read_csv(B / 'data/target_v3.csv')
tab = pd.read_csv(V3 / 'dataset/ASR_data_without_error_unlabeled_OMS.csv')
desc = ['LCD (Å)', 'PLD (Å)', 'Density (g/cm3)', 'ASA (m2/g)', 'PV (cm3/g)', 'VF']
d = lab.merge(t, on='coreid', validate='one_to_one').merge(tab[['coreid'] + desc], on='coreid', validate='one_to_one')
assert len(d) == 2674
d[['coreid', 'KH_Label', 'K_H(mmol/g) Pa)'] + desc].to_csv(D / 'dataset/fig_data_slim.csv', index=False)
f1 = lab.merge(tab, on='coreid', validate='one_to_one')
f1[['coreid', 'KH_Label'] + [c for c in tab.columns if c != 'coreid']].to_csv(D / 'dataset/fig1_data.csv', index=False)
g = pd.read_csv(I / 'grouping_cn/groups_2676/split_assignment_new.csv')
g = g[g.coreid.isin(d.coreid)]; assert len(g) == 2674
g.to_csv(D / 'splits/split_assignment_new.csv', index=False)
for k in range(5):
    shutil.copy(I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json', D / f'splits/group/split_fold{k}.json')

# ---- UMAP (package script, unchanged; cached)
h = hashlib.sha256()
for f in [D / 'dataset/fig_data_slim.csv', D / 'splits/split_assignment_new.csv'] + sorted((D / 'splits/group').glob('*.json')):
    h.update(f.read_bytes())
U = CACHE / 'umap' / h.hexdigest()[:16]
if not (U / 'figures/Figure1_umap_coordinates.csv').exists():
    if U.exists():
        shutil.rmtree(U)
    (U / 'code').mkdir(parents=True)
    for f in ('fig1_kh_umap_cv5.py', 'panel_font.py'):
        shutil.copy(PKG / 'code/7_figures' / f, U / 'code' / f)
    env = dict(os.environ, FIG_DATA=str(D / 'dataset/fig_data_slim.csv'), SPLIT_DIR=str(D / 'splits'), CUDA_VISIBLE_DEVICES='',
               MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', NUMBA_NUM_THREADS='4')
    r = subprocess.run(['taskset', '-c', '0-7', str(ROOT / 'envs/ysh_fig/bin/python'), '-I', 'code/fig1_kh_umap_cv5.py'],
                       cwd=U, env=env, capture_output=True, text=True)
    (U / 'stdout.txt').write_text(r.stdout + r.stderr)
    if not (U / 'figures/Figure1_umap_coordinates.csv').exists():   # the script writes the coordinates and stats before
        print('UMAP failed:', r.stderr[-2000:])                    # drawing its own Figure1.png, which needs Arial Bold
        missing.append('umap_coordinates.csv (UMAP script failed)')
if (U / 'figures/Figure1_umap_coordinates.csv').exists():
    shutil.copy(U / 'figures/Figure1_umap_coordinates.csv', D / 'umap_coordinates.csv')
    shutil.copy(U / 'figures/Figure1_umap_stats.json', FB / 'umap_stats.json')

# ---- IRMOF-1 grid (independent of the runs; cached)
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


# ---- run-dependent files, exactly as v3 prep_figbuild.py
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
REN = {'MEFNet (Mean)': 'CMoNet (Mean)', 'MEFNet (GCCA)': 'CMoNet (GCCA)'}
if need(AN / 'aggregate_cv/cv_common_runs.csv'):
    c = pd.read_csv(AN / 'aggregate_cv/cv_common_runs.csv'); c['model'] = c.model.replace(REN)
    c = c[c.model.isin(['CMoNet (GCCA)', 'MOFormer'])][['model', 'fold', 'seed', 'roc_auc']].sort_values(['model', 'fold', 'seed'])
    c.to_csv(D / 'common_set_auc.csv', index=False, float_format='%.6f')
if need(AN / 'aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv'):
    u = pd.read_csv(AN / 'aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv'); u['model'] = u.model.replace(REN)
    u[['model', 'fold', 'seed', 'accuracy_material', 'f1_weighted_material', 'roc_auc_material']].to_csv(
        D / 'ungrouped_material_runs.csv', index=False, float_format='%.6f')
if need(AN / 'split34_paired.csv'):
    s = pd.read_csv(AN / 'split34_paired.csv'); s = s[(s.set == 'material') & (s.metric == 'auc')]
    L = {'GCCA': 'CMoNet (GCCA)', 'CGCNN': 'CGCNN', 'PMT': 'PMTransformer', 'MOFormer': 'MOFormer'}
    pd.DataFrame(dict(model=s.A.str.split(' | ', regex=False).str[0].map(L), n_mof=s.n, split_mean_ungrouped=s.fold_mean_a,
                      split_mean_group=s.fold_mean_b, diff_split_mean=s.diff_fold, diff_pooled=s.diff_pooled, ci_lo=s.ci_lo,
                      ci_hi=s.ci_hi, p_boot=s.p_boot)).to_csv(D / 'leakage_pooled_auc.csv', index=False)

# ---- Figure S9 input (as make_s9.py; score shifted by +3.5, see above)
P13 = AR / 'predictions/predictions_group_cv.csv'
if need(P13):
    P = pd.read_csv(P13); shutil.copy(P13, FB / 's9_predictions.csv')
    MODELS = {'CMoNet (GCCA)': 'gcca', 'PMTransformer': 'pmt', 'CGCNN': 'cgcnn', 'MOFormer': 'moformer'}
    S9 = FB / 's9_input'; args = []
    for m, tag in MODELS.items():
        x = P[P.model == m]
        if x.empty:
            missing.append(f'R13 predictions of {m}'); continue
        for (k, s), gg in x.groupby(['split', 'seed']):
            dd = S9 / tag / f'{tag}_f{k}_s{s}'; dd.mkdir(parents=True)
            gg.assign(y_pred=(gg.score >= -3).astype(int), y_pred_proba=gg.score + 3.5)[
                ['mof_id', 'group_id', 'y_true', 'y_pred', 'y_pred_proba']].to_csv(dd / 'test_predictions.csv', index=False)
        args.append(f'{m}=s9_input/{tag}/*/test_predictions.csv')
    (FB / 's9_models.json').write_text(json.dumps(args))
(FB / 'missing_inputs.txt').write_text('\n'.join(missing) + ('\n' if missing else ''))
print('figbuild ->', FB, '| missing inputs:', missing or 'none')
