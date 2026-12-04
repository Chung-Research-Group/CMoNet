#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/paper_extras.py. Changes only:
  * input: ../predictions/predictions_{group_cv,ungrouped}.csv (stage B regression runs) and the stats_cv5_B.py
    outputs; score = predicted log10 K_H instead of y_pred_proba, hard call score >= -3 instead of p >= 0.5
  * groups: groups_2676 restricted to the 2,674 v3 structures (common_B.GID / GSIZE)
  * models without finished runs (or pairs without results in nested_paired.csv) are skipped with a note instead of
    the assert; Table S7 'Split k' columns are empty for splits not yet finished
  * Figure 3b / Section 3.4 (leakage_material.json, section34_numbers.json): every model with stage B ungrouped runs
    (CMoNet (Mean); instruction 25: + CGCNN, PMTransformer, MOFormer from runs/ungrouped_bench)]
Writes (into $STAGEB_OUT/main_comparison/analysis):
  TableS6_pairwise.csv, TableS7_per_split.csv, confusion_counts.csv, leakage_material.json, section34_numbers.json
Material = (group_id, y_true); scores averaged over the structures of a material; threshold -3."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as _O, THR, SHORT, GSIZE   # noqa: E402

PR = _O / 'predictions'; ST = OUT = str(_O / 'main_comparison/analysis')
LABEL = {'Mean': 'CMoNet (Mean)', 'Gate': 'CMoNet (Gate)', 'GCCA': 'CMoNet (GCCA)', 'PMT': 'PMTransformer'}
lab = lambda m: LABEL.get(m, m)
ORDER = ['GCCA', 'Mean', 'Gate', 'CGCNN', 'PMT', 'MOFormer', 'w/o volume', 'w/o charge', 'w/o grid', 'Graph only',
         'Graph only w/o charge', 'w/o graph', 'Grid only']
gsize = GSIZE

# ---------- Table S7 ----------
R = pd.read_csv(os.path.join(ST, 'nested_per_run.csv'))
G = pd.read_csv(PR / 'predictions_group_cv.csv').rename(columns={'split': 'fold', 'group_id': 'g'})
G['model'] = G.model.map(lambda m: SHORT.get(m, m))
P = {m: G[G.model == m] for m in ORDER if (G.model == m).any()}
for m in ORDER:
    if m not in P:
        print(f'[skip] {lab(m)}: no finished run')
rows = []
fill = lambda s: [s.get(k, '') for k in range(5)]
for block, col in (('ROC-AUC', 'auc'), ('Accuracy', 'acc')):
    rows.append([block] + [''] * 5)
    for m in ORDER:
        r = R[R.model == m].groupby('fold')[col].agg(['mean', 'std', 'size'])
        rows.append([lab(m)] + fill({k: (f"{a:.2f} ± {b:.2f}" + ('' if n == 3 else f' ({n} seeds)')) for k, a, b, n in zip(r.index, r['mean'], r['std'], r['size'])}))
rows.append(['Predicted hydrophilic (%)'] + [''] * 5)
for m in ORDER:
    if m not in P:
        rows.append([lab(m)] + [''] * 5); continue
    M = P[m].groupby(['fold', 'seed', 'g', 'y_true'], as_index=False).score.mean()
    fr = (M.score >= THR).groupby([M.fold, M.seed]).mean().mul(100).groupby('fold').agg(['min', 'max'])
    rows.append([lab(m)] + fill({k: f"{a:.0f}–{b:.0f}" for k, a, b in zip(fr.index, fr['min'], fr['max'])}))
pd.DataFrame(rows, columns=['Model'] + [f'Split {i}' for i in range(1, 6)]).to_csv(os.path.join(OUT, 'TableS7_per_split.csv'), index=False)

# ---------- Table S6 ----------
T = pd.read_csv(os.path.join(ST, 'nested_paired.csv')) if os.path.getsize(os.path.join(ST, 'nested_paired.csv')) > 1 else pd.DataFrame(columns=['A', 'B'])
PAIRS = [('Mean', 'Gate'), ('GCCA', 'Mean'), ('GCCA', 'Gate'), ('GCCA', 'CGCNN'), ('GCCA', 'PMT'), ('GCCA', 'MOFormer'),
         ('GCCA', 'w/o volume'), ('GCCA', 'w/o charge'), ('GCCA', 'w/o grid'), ('GCCA', 'Graph only'),
         ('GCCA', 'Graph only w/o charge'), ('Graph only', 'Graph only w/o charge'), ('Graph only w/o charge', 'CGCNN'),
         ('GCCA', 'w/o graph'), ('GCCA', 'Grid only'), ('w/o graph', 'Grid only')]
def pfmt(p): return 'n/a' if not np.isfinite(p) else '< 0.001' if p < 0.001 else f'{p:.3f}'
def sg(x): return f'{x:+.3f}'.replace('-', '−')
rows = []
for a, b in PAIRS:
    t = T[(T.A == a) & (T.B == b)].set_index('metric')
    if len(t) != 5:
        print(f'[skip] Table S6 {lab(a)} vs {lab(b)}: not in nested_paired.csv (runs missing)'); continue
    mc = float(t.loc['acc', 'mcnemar'].split('p=')[1])
    ci = lambda k: f"{sg(t.loc[k, 'diff_pooled'])} [{sg(t.loc[k, 'ci_lo'])}, {sg(t.loc[k, 'ci_hi'])}]"
    rows.append(dict(Comparison=f'{lab(a)} vs {lab(b)}',
                     dROC_AUC=f"{sg(t.loc['auc', 'diff_fold'])} ({t.loc['auc', 'fold_wins']}, {pfmt(t.loc['auc', 'p_t_fold'])})",
                     dAccuracy_CI=ci('acc'), McNemar_p=pfmt(mc), dMCC_CI=ci('mcc'), dRecall_CI=ci('rec1')))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'TableS6_pairwise.csv'), index=False)

# ---------- confusion counts and precision ----------
rows = []
for m in ORDER:
    if m not in P:
        continue
    M = P[m].groupby(['seed', 'g', 'y_true'], as_index=False).score.mean()
    E = M.groupby(['g', 'y_true'], as_index=False).score.mean()
    y = E.y_true.values; yp = (E.score.values >= THR).astype(int)
    tn, fp = int(((y == 0) & (yp == 0)).sum()), int(((y == 0) & (yp == 1)).sum())
    fn, tp = int(((y == 1) & (yp == 0)).sum()), int(((y == 1) & (yp == 1)).sum())
    rows.append(dict(model=lab(m), TN=tn, FP=fp, FN=fn, TP=tp, n=len(E), errors=fp + fn, accuracy=(tn + tp) / len(E),
                     recall_hydrophilic=tp / (tp + fn), precision_hydrophobic=tn / (tn + fn) if tn + fn else np.nan,
                     precision_hydrophilic=tp / (tp + fp) if tp + fp else np.nan, n_splits=int(P[m].fold.nunique())))
pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT, 'confusion_counts.csv'), index=False)

# ---------- Figure 3b and Section 3.4 (CMoNet (Mean) only) ----------
U = pd.read_csv(PR / 'predictions_ungrouped.csv').rename(columns={'split': 'fold', 'group_id': 'g'}) if (PR / 'predictions_ungrouped.csv').exists() else None
leak = {}
for m in ['GCCA', 'CGCNN', 'PMT', 'MOFormer']:
    if U is None or not (U.model == lab(m)).any() or m not in P:
        print(f'[skip] Figure 3b {lab(m)}: no stage B ungrouped (or group) run'); continue
    Rr = U[U.model == lab(m)].copy(); ok = Rr.groupby('fold').seed.nunique(); Rr = Rr[Rr.fold.isin(ok[ok == 3].index)]  # splits with 3 seeds
    Rr['seed'] = Rr.seed.astype(str); first = Rr.seed.iloc[0]
    cnt = Rr[Rr.seed == first].groupby(['fold', 'g']).size()          # test structures of group g in fold f
    Rr['leak'] = [gsize[g] - cnt[(f, g)] > 0 for f, g in zip(Rr.fold, Rr.g)]
    Rm = Rr.groupby(['seed', 'fold', 'g', 'y_true', 'leak'], as_index=False).score.mean()
    Gp = P[m].assign(seed=P[m].seed.astype(str)); Gm = Gp.groupby(['seed', 'g', 'y_true'], as_index=False).score.mean()
    J = Rm.merge(Gm, on=['seed', 'g', 'y_true'], suffixes=('_r', '_g'))
    leak[lab(m)] = {}
    for lv in (False, True):
        x = J[J.leak == lv]
        leak[lab(m)]['with_duplicate' if lv else 'without_duplicate'] = dict(
            ungrouped=float(np.mean([roc_auc_score(z.y_true, z.score_r) for _, z in x.groupby('seed')])),
            group_based=float(np.mean([roc_auc_score(z.y_true, z.score_g) for _, z in x.groupby('seed')])),
            n_material_fold_pairs=int(len(x[x.seed == first])))
    leak[lab(m)]['n_ungrouped_runs'] = int(Rr[['fold', 'seed']].drop_duplicates().shape[0])
    leak[lab(m)]['n_group_runs_matched'] = int(Gp[['fold', 'seed']].drop_duplicates().shape[0])
    if m == 'GCCA':
        one = Rm[Rm.seed == first]
        leak['share_test_MOFs_with_duplicate'] = dict(n_with=int(one.leak.sum()), n_total=int(len(one)),
                                                       share=float(one.leak.mean()), ungrouped_folds=sorted(map(int, one.fold.unique())))
json.dump(leak, open(os.path.join(OUT, 'leakage_material.json'), 'w'), indent=1)

sec = {}
if os.path.exists(os.path.join(ST, 'split34_summary_material.csv')):
    S = {u: pd.read_csv(os.path.join(ST, f'split34_summary_{u}.csv'), header=[0, 1], index_col=0) for u in ('material', 'structure')}
    Q = pd.read_csv(os.path.join(ST, 'split34_paired.csv'))
    for m in ['GCCA', 'PMT', 'CGCNN', 'MOFormer']:
        s = S['material']
        if f'{m} | random' not in s.index or f'{m} | group' not in s.index or not len(Q):
            continue
        d = {}
        for k in ('auc', 'acc', 'f1w'):
            g, r = s.loc[f'{m} | group', (k, 'mean')], s.loc[f'{m} | random', (k, 'mean')]
            q = Q[(Q.set == 'material') & (Q.A == f'{m} | random') & (Q.metric == k)].iloc[0]
            d[k] = dict(group=g, ungrouped=r, change=r - g, splits_higher=q.fold_wins,
                        note='group / ungrouped = mean over all finished splits of each; change and splits_higher on common splits')
        d['acc_structure_ungrouped'] = S['structure'].loc[f'{m} | random', ('acc', 'mean')]
        sec[lab(m)] = d
json.dump(sec, open(os.path.join(OUT, 'section34_numbers.json'), 'w'), indent=1)
print('written to', OUT)
