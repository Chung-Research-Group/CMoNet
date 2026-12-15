#!/usr/bin/env python3
"""All models on the five grouped splits, the ungrouped splits, and Tables 1, 2, S12, S13.

Input: ../predictions/predictions_{group_cv,ungrouped}.csv (predictions/make_predictions.py) and the run folders.
A MOF (evaluation unit) is a (group_id, y_true) pair; its score is the mean predicted log10 K_H of its structures; it is
predicted hydrophilic when the score >= -3. Split statistics use the mean over the three seeds of a split.
Tests (paired_tests.csv): corrected resampled t-test on the five split differences (p_t_fold, interval nb_ci_*),
bootstrap over splits and MOFs (fc_ci_*: splits drawn with replacement, then MOFs within each drawn split, the same
draw for both models and all seeds; 2,000 draws), bootstrap over the pooled MOFs and seeds (ci_*, p_boot; 2,000 draws,
one random stream in the order of PAIRS), and McNemar's test on the seed-averaged predictions.
Outputs (analysis/main_results/main_comparison/):
  per_run.csv, summary.csv, pred_hydrophilic_fraction.csv, paired_tests.csv, confusion_counts.csv,
  ungrouped_vs_grouped.csv, ungrouped_vs_grouped_summary_{structure,material}.csv, leakage_material.json,
  common_set_{runs,summary,paired}.csv, ungrouped/{structure,material}_{runs,summary,common_set_runs,common_set_summary}.csv,
  tables/{table1,table2,table1_2_numeric,table_s12,table_s12_formatted,table_s13}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import (FOLDS, GID, GROUP_MODELS, GSIZE, PR, RUNS, SEEDS, SHORT, THR, UNG_MODELS,  # noqa: E402
                    out_dir, read_pred, split_json)

O = out_dir('main_results/main_comparison')
(O / 'tables').mkdir(exist_ok=True)
(O / 'ungrouped').mkdir(exist_ok=True)
NAME = {m: SHORT.get(m, m) for m in GROUP_MODELS}               # short names used in the files of this folder
LABEL = {v: k for k, v in SHORT.items()}
lab = lambda m: LABEL.get(m, m)                                   # short name -> name in the paper
M = ['acc', 'auc', 'mcc', 'rec1', 'f1w']
rng = np.random.default_rng(0)


def load(f, unit, tag=''):
    """Predictions per MOF (unit 'material') or per structure, with a key per test item."""
    P = pd.read_csv(f).rename(columns={'split': 'fold', 'group_id': 'g'})
    P['model'] = P.model.map(lambda m: NAME.get(m, m)) + tag
    if unit == 'material':
        P = P.groupby(['model', 'fold', 'seed', 'g', 'y_true'], as_index=False)['score'].mean()
        P['key'] = P.g.astype(str) + '_' + P.y_true.astype(str)
    else:
        P['key'] = P.mof_id
    return P[['model', 'fold', 'seed', 'key', 'y_true', 'score']]


def nb(d):
    """Corrected resampled t-test of split differences d: p-value and 95% interval."""
    d = np.asarray(d, float)
    J = len(d)
    if J < 2:
        return np.nan, np.nan, np.nan
    se = np.sqrt((1 / J + 0.2 / 0.7) * d.var(ddof=1))
    m = d.mean()
    T975 = stats.t.ppf(0.975, J - 1)
    p = 2 * stats.t.sf(abs(m / se), J - 1) if se > 0 else (0.0 if m != 0 else 1.0)
    return p, m - T975 * se, m + T975 * se


def full_folds(P, m):
    """Splits in which model m has all three seeds."""
    c = P[P.model == m].groupby('fold').seed.nunique()
    return set(c[c == 3].index)


def fast(y, p):
    """accuracy, ROC-AUC, MCC, recall (hydrophilic), weighted F1 of scores p at the threshold."""
    y = np.asarray(y)
    p = np.asarray(p)
    yh = p >= THR
    tp = (yh & (y == 1)).sum()
    tn = (~yh & (y == 0)).sum()
    fp = (yh & (y == 0)).sum()
    fn = (~yh & (y == 1)).sum()
    acc = (tp + tn) / len(y)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    rec1 = tp / (tp + fn) if tp + fn else 0.0
    r = stats.rankdata(p)
    n1 = (y == 1).sum()
    n0 = len(y) - n1
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    p1 = tp / (tp + fp) if tp + fp else 0
    f11 = 2 * p1 * rec1 / (p1 + rec1) if p1 + rec1 else 0
    r0 = tn / (tn + fp) if tn + fp else 0
    p0 = tn / (tn + fn) if tn + fn else 0
    f10 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0
    return np.array([acc, auc, mcc, rec1, (n1 * f11 + n0 * f10) / len(y)])


def fold_cluster(P, a, b, keys, folds, B=2000):
    """95% interval of A - B by the bootstrap over splits and MOFs."""
    rg = np.random.default_rng(0)
    blocks = []
    for f in sorted(folds):
        Q = P[P.model.isin([a, b]) & (P.fold == f) & P.key.isin(keys)]
        W = Q.pivot_table(index=['key', 'y_true'], columns=['model', 'seed'], values='score').dropna()
        seeds = sorted(set(s for m, s in W.columns if m == a) & set(s for m, s in W.columns if m == b))
        blocks.append((W.index.get_level_values('y_true').values, W[[(a, s) for s in seeds]].values,
                       W[[(b, s) for s in seeds]].values))

    def stat(bl, ix):
        """Mean over seeds of the metric differences on the drawn MOFs."""
        y, Am, Bm = bl
        return np.mean([fast(y[ix], Am[ix, i]) - fast(y[ix], Bm[ix, i]) for i in range(Am.shape[1])], axis=0)

    boot = np.empty((B, 5))
    for t in range(B):
        ks = rg.integers(0, len(blocks), len(blocks))
        boot[t] = np.mean([stat(blocks[k], rg.integers(0, len(blocks[k][0]), len(blocks[k][0]))) for k in ks], axis=0)
    return np.percentile(boot, [2.5, 97.5], axis=0)


def per_run(P):
    """Metrics of every (model, split, seed)."""
    return pd.DataFrame([dict(model=m, fold=f, seed=s, n=len(g), **dict(zip(M, fast(g.y_true, g.score))))
                         for (m, f, s), g in P.groupby(['model', 'fold', 'seed'])])


def summary(R):
    """Mean and SD over the split averages."""
    return R.groupby(['model', 'fold'])[M].mean().groupby('model').agg(['mean', 'std'])


def compare(P, a, b, B=2000, label='', pooled_dedup=False, fc=True):
    """Paired comparison of models a and b (rows per metric). pooled_dedup: a MOF key can occur in several splits of
    the ungrouped splits; its scores are first averaged per seed."""
    folds = full_folds(P, a) & full_folds(P, b)
    P = P[P.fold.isin(folds)]
    Q = P[P.model.isin([a, b])]
    if pooled_dedup:
        Q = Q.groupby(['model', 'seed', 'key', 'y_true'], as_index=False)['score'].mean()
    W = Q.pivot_table(index=['key', 'y_true'], columns=['model', 'seed'], values='score')
    seeds = sorted(set(s for m, s in W.columns if m == a) & set(s for m, s in W.columns if m == b))
    sub = W[[(a, s) for s in seeds] + [(b, s) for s in seeds]].dropna()
    y = sub.index.get_level_values('y_true').values
    Am = sub[[(a, s) for s in seeds]].values
    Bm = sub[[(b, s) for s in seeds]].values
    obs = np.mean([fast(y, Am[:, i]) - fast(y, Bm[:, i]) for i in range(len(seeds))], axis=0)
    boot = np.empty((B, 5))
    for t in range(B):
        ix = rng.integers(0, len(y), len(y))
        sx = rng.integers(0, len(seeds), len(seeds))
        boot[t] = np.mean([fast(y[ix], Am[ix, i]) - fast(y[ix], Bm[ix, i]) for i in sx], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    pb = np.minimum(1, 2 * np.minimum((boot <= 0).mean(0), (boot >= 0).mean(0)))
    keys = set(sub.index.get_level_values('key'))
    ra = per_run(P[(P.model == a) & P.key.isin(keys)])
    rb = per_run(P[(P.model == b) & P.key.isin(keys)])
    j = ra.merge(rb, on=['fold', 'seed'], suffixes=('_a', '_b'))
    ca = (Am.mean(1) >= THR) == (y == 1)
    cb = (Bm.mean(1) >= THR) == (y == 1)
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p_mc = stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0
    fcl, fch = fold_cluster(P, a, b, keys, folds) if fc else (np.full(5, np.nan), np.full(5, np.nan))
    out = []
    for i, k in enumerate(M):
        da = j.groupby('fold')[k + '_a'].mean()
        db = j.groupby('fold')[k + '_b'].mean()
        dfold = (da - db).values
        out.append(dict(set=label, A=a, B=b, metric=k, n=len(y), n_splits=len(dfold), fold_mean_a=da.mean(),
                        fold_mean_b=db.mean(), diff_fold=dfold.mean(), fold_wins=f"{(dfold > 0).sum()}/{len(dfold)}",
                        p_t_fold=nb(dfold)[0], nb_ci_lo=nb(dfold)[1], nb_ci_hi=nb(dfold)[2],
                        p_t_fold_uncorrected=stats.ttest_1samp(dfold, 0).pvalue if len(dfold) > 1 else np.nan,
                        fc_ci_lo=fcl[i], fc_ci_hi=fch[i], diff_pooled=obs[i], ci_lo=lo[i], ci_hi=hi[i], p_boot=pb[i],
                        mcnemar=f"{n10} vs {n01}, p={p_mc:.3g}" if k == 'acc' else ''))
    return out


# ---------------- grouped splits ----------------
P = load(PR / 'predictions_group_cv.csv', 'material')
R = per_run(P)
R.to_csv(O / 'per_run.csv', index=False)
S = summary(R)
S.round(4).to_csv(O / 'summary.csv')
calib = P.assign(pred1=P.score >= THR).groupby(['model', 'fold', 'seed']).pred1.mean().groupby('model').agg(['min', 'max'])
calib.round(3).to_csv(O / 'pred_hydrophilic_fraction.csv')
PAIRS = [('GCCA', 'CGCNN'), ('Gate', 'CGCNN'), ('Mean', 'CGCNN'), ('Mean', 'Gate'), ('GCCA', 'Mean'),
         ('GCCA', 'PMT'), ('GCCA', 'MOFormer'), ('PMT', 'CGCNN'),
         ('GCCA', 'w/o charge'), ('Graph only', 'Graph only w/o charge'), ('GCCA', 'Graph only w/o charge'),
         ('w/o charge', 'CGCNN'), ('Graph only', 'CGCNN'), ('Graph only w/o charge', 'CGCNN'),
         ('GCCA', 'w/o volume'), ('GCCA', 'w/o grid'), ('GCCA', 'Graph only'), ('GCCA', 'w/o graph'), ('GCCA', 'Grid only'),
         ('GCCA', 'Gate'), ('w/o graph', 'Grid only')]
T = pd.DataFrame([r for a, b in PAIRS for r in compare(P, a, b, label='grouped')])
T.to_csv(O / 'paired_tests.csv', index=False)

# ---------------- ungrouped against grouped splits ----------------
rows = []
UNG = ['GCCA', 'CGCNN', 'PMT', 'MOFormer']
for unit in ('structure', 'material'):
    G = load(PR / 'predictions_group_cv.csv', unit, ' | group')
    G = G[G.model.str.split(' | ', regex=False).str[0].isin(UNG)]
    Rn = load(PR / 'predictions_ungrouped.csv', unit, ' | ungrouped')
    Q = pd.concat([G, Rn], ignore_index=True)
    summary(per_run(Q)).round(4).to_csv(O / f'ungrouped_vs_grouped_summary_{unit}.csv')
    for m in UNG:
        rows += compare(Q, m + ' | ungrouped', m + ' | group', label=unit, pooled_dedup=(unit == 'material'), fc=False)
pd.DataFrame(rows).to_csv(O / 'ungrouped_vs_grouped.csv', index=False)

# ---------------- Table S13 (per split), Table S12 (pairs), confusion counts ----------------
ORDER = ['GCCA', 'Mean', 'Gate', 'CGCNN', 'PMT', 'MOFormer', 'w/o volume', 'w/o charge', 'w/o grid', 'Graph only',
         'Graph only w/o charge', 'w/o graph', 'Grid only']
G = pd.read_csv(PR / 'predictions_group_cv.csv').rename(columns={'split': 'fold', 'group_id': 'g'})
G['model'] = G.model.map(lambda m: SHORT.get(m, m))
PM = {m: G[G.model == m] for m in ORDER}
rows = []
for block, col in (('ROC-AUC', 'auc'), ('Accuracy', 'acc')):
    rows.append([block] + [''] * 5)
    for m in ORDER:
        r = R[R.model == m].groupby('fold')[col].agg(['mean', 'std'])
        rows.append([lab(m)] + [f"{a:.2f} ± {b:.2f}" for a, b in zip(r['mean'], r['std'])])
rows.append(['Predicted hydrophilic (%)'] + [''] * 5)
for m in ORDER:
    Mm = PM[m].groupby(['fold', 'seed', 'g', 'y_true'], as_index=False).score.mean()
    fr = (Mm.score >= THR).groupby([Mm.fold, Mm.seed]).mean().mul(100).groupby('fold').agg(['min', 'max'])
    rows.append([lab(m)] + [f"{a:.0f}–{b:.0f}" for a, b in zip(fr['min'], fr['max'])])
pd.DataFrame(rows, columns=['Model'] + [f'Split {i}' for i in range(1, 6)]).to_csv(O / 'tables/table_s13.csv', index=False)

S12 = [('Mean', 'Gate'), ('GCCA', 'Mean'), ('GCCA', 'Gate'), ('GCCA', 'CGCNN'), ('GCCA', 'PMT'), ('GCCA', 'MOFormer'),
       ('GCCA', 'w/o volume'), ('GCCA', 'w/o charge'), ('GCCA', 'w/o grid'), ('GCCA', 'Graph only'),
       ('GCCA', 'Graph only w/o charge'), ('Graph only', 'Graph only w/o charge'), ('Graph only w/o charge', 'CGCNN'),
       ('GCCA', 'w/o graph'), ('GCCA', 'Grid only'), ('w/o graph', 'Grid only')]
pfmt = lambda p: 'n/a' if not np.isfinite(p) else '< 0.001' if p < 0.001 else f'{p:.3f}'
sg = lambda x: 'n/a' if x != x else f'{x:+.3f}'.replace('-', '−')
rows, rows2 = [], []
for a, b in S12:
    t = T[(T.A == a) & (T.B == b)].set_index('metric')
    mc = float(t.loc['acc', 'mcnemar'].split('p=')[1])
    ci = lambda k: f"{sg(t.loc[k, 'diff_pooled'])} [{sg(t.loc[k, 'ci_lo'])}, {sg(t.loc[k, 'ci_hi'])}]"
    rows.append(dict(Comparison=f'{lab(a)} vs {lab(b)}',
                     dROC_AUC=f"{sg(t.loc['auc', 'diff_fold'])} ({t.loc['auc', 'fold_wins']}, {pfmt(t.loc['auc', 'p_t_fold'])})",
                     dAccuracy_CI=ci('acc'), McNemar_p=pfmt(mc), dMCC_CI=ci('mcc'), dRecall_CI=ci('rec1')))
    r = dict(Comparison=f'{lab(a)} vs {lab(b)}')
    for k, h in (('auc', 'dROC_AUC'), ('acc', 'dAccuracy'), ('mcc', 'dMCC'), ('rec1', 'dRecall')):
        x = t.loc[k]
        r[h] = f"{sg(x.diff_fold)} ({x.fold_wins}, p {pfmt(x.p_t_fold)}) [{sg(x.fc_ci_lo)}, {sg(x.fc_ci_hi)}]"
    rows2.append(r)
pd.DataFrame(rows).to_csv(O / 'tables/table_s12.csv', index=False)
pd.DataFrame(rows2).to_csv(O / 'tables/table_s12_formatted.csv', index=False)

rows = []
for m in ORDER:
    Mm = PM[m].groupby(['seed', 'g', 'y_true'], as_index=False).score.mean()
    E = Mm.groupby(['g', 'y_true'], as_index=False).score.mean()          # three-run ensemble
    y = E.y_true.values
    yp = (E.score.values >= THR).astype(int)
    tn, fp = int(((y == 0) & (yp == 0)).sum()), int(((y == 0) & (yp == 1)).sum())
    fn, tp = int(((y == 1) & (yp == 0)).sum()), int(((y == 1) & (yp == 1)).sum())
    rows.append(dict(model=lab(m), TN=tn, FP=fp, FN=fn, TP=tp, n=len(E), errors=fp + fn, accuracy=(tn + tp) / len(E),
                     recall_hydrophilic=tp / (tp + fn), precision_hydrophobic=tn / (tn + fn) if tn + fn else np.nan,
                     precision_hydrophilic=tp / (tp + fp) if tp + fp else np.nan, n_splits=int(PM[m].fold.nunique())))
pd.DataFrame(rows).round(3).to_csv(O / 'confusion_counts.csv', index=False)

# ---------------- Figure 4: test MOFs with and without a duplicate in training ----------------
U = pd.read_csv(PR / 'predictions_ungrouped.csv').rename(columns={'split': 'fold', 'group_id': 'g'})
leak = {}
for m in UNG:
    Rr = U[U.model == lab(m)].copy()
    Rr['seed'] = Rr.seed.astype(str)
    first = Rr.seed.iloc[0]
    cnt = Rr[Rr.seed == first].groupby(['fold', 'g']).size()          # test structures of group g in split f
    Rr['leak'] = [GSIZE[g] - cnt[(f, g)] > 0 for f, g in zip(Rr.fold, Rr.g)]
    Rm = Rr.groupby(['seed', 'fold', 'g', 'y_true', 'leak'], as_index=False).score.mean()
    Gp = PM[m].assign(seed=PM[m].seed.astype(str))
    Gm = Gp.groupby(['seed', 'g', 'y_true'], as_index=False).score.mean()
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
                                                       share=float(one.leak.mean()),
                                                       ungrouped_folds=sorted(map(int, one.fold.unique())))
json.dump(leak, open(O / 'leakage_material.json', 'w'), indent=1)

# ---------------- metrics on the MOFs every model can process (common set) ----------------
COLS = ['accuracy', 'f1_weighted', 'roc_auc', 'hydrophilic_recall', 'hydrophilic_f1', 'mcc']


def cls_metrics(y, p):
    """Classification metrics of scores p at the threshold."""
    yh = (p >= THR).astype(int)
    return dict(accuracy=accuracy_score(y, yh), f1_weighted=f1_score(y, yh, average='weighted'), roc_auc=roc_auc_score(y, p),
                hydrophilic_recall=recall_score(y, yh, zero_division=0), hydrophilic_f1=f1_score(y, yh, zero_division=0),
                mcc=matthews_corrcoef(y, yh))


def material_metrics(df):
    """Metrics per MOF of one run."""
    g = df.groupby(['group_id', 'y_true'], as_index=False)['score'].mean()
    return dict(n_structures=len(df), n_materials=len(g), **cls_metrics(g['y_true'].to_numpy(), g['score'].to_numpy()))


def summarize(runs, cols=COLS, extra=('n_materials',)):
    """Mean over the split means, SD of the split means (sd_fold) and mean SD over the seeds of a split (sd_seed)."""
    rows = []
    for model, t in runs.groupby('model', sort=False):
        fm = t.groupby('fold')[cols].mean()
        r = dict(model=model, n_runs=len(t), n_folds=len(fm), **{f'{e}_mean': t[e].mean() for e in extra})
        for c in cols:
            r[f'{c}_mean'] = fm[c].mean()
            r[f'{c}_sd_fold'] = fm[c].std(ddof=1)
            r[f'{c}_sd_seed'] = t.groupby('fold')[c].std(ddof=1).mean()
        rows.append(r)
    return pd.DataFrame(rows)


CS = ['CMoNet (GCCA)', 'CMoNet (Mean)', 'CMoNet (Gate)', 'w/o volume', 'w/o charge', 'w/o volume (Mean)', 'w/o charge (Mean)',
      'w/o grid', 'Graph only', 'w/o graph', 'Grid only', 'Graph only w/o charge', 'CGCNN', 'MOFormer', 'PMTransformer']
preds = {}                                                         # all network models; not the descriptor random forest
for model in CS:
    exp, pre = GROUP_MODELS[model]
    for k in FOLDS:
        tset = set(split_json(k)['test'])
        for s in SEEDS:
            d = RUNS / exp / f'{pre}_f{k}_s{s}'
            x = read_pred(d)
            assert set(x.mof_id) <= tset and (exp not in ('group', 'cgcnn') or set(x.mof_id) == tset), d
            preds[(model, k, s)] = x
rows = []
for k in FOLDS:
    common = set.intersection(*[set(d['mof_id']) for key, d in preds.items() if key[1] == k])
    for (m, kk, s), d in preds.items():
        if kk == k:
            rows.append(dict(model=m, fold=k, seed=s, **material_metrics(d[d['mof_id'].isin(common)])))
cr = pd.DataFrame(rows)
cr.to_csv(O / 'common_set_runs.csv', index=False, float_format='%.6f')
summarize(cr).to_csv(O / 'common_set_summary.csv', index=False, float_format='%.4f')
fm = cr.groupby(['model', 'fold'])[COLS].mean()
ref = 'CMoNet (GCCA)'
pr = []
for m in cr.model.unique():
    if m == ref:
        continue
    for c in COLS:
        dif = fm.loc[ref][c] - fm.loc[m][c]
        pr.append(dict(reference=ref, model=m, metric=c, mean_diff=dif.mean(), sd_diff=dif.std(ddof=1), n_folds=len(dif),
                       folds_reference_higher=int((dif > 0).sum()), **{f'fold{k}': v for k, v in dif.items()}))
pd.DataFrame(pr).to_csv(O / 'common_set_paired.csv', index=False, float_format='%.4f')

# ---------------- ungrouped splits: per structure and per MOF ----------------


def both(df):
    """Metrics per structure and per MOF of one run."""
    s = cls_metrics(df['y_true'].to_numpy(), df['score'].to_numpy())
    g = df.groupby(['group_id', 'y_true'], as_index=False)['score'].mean()
    m = cls_metrics(g['y_true'].to_numpy(), g['score'].to_numpy())
    return dict(n_structures=len(df), n_materials=len(g), **{f'{k}_structure': v for k, v in s.items()},
                **{f'{k}_material': v for k, v in m.items()})


UCOLS = [f'{c}_{lv}' for lv in ('structure', 'material') for c in COLS]
for unit in ('structure', 'material'):
    up = {}
    for model in ['CMoNet (GCCA)', 'CMoNet (Mean)', 'CGCNN', 'MOFormer', 'PMTransformer']:
        exp, pre = UNG_MODELS[model]
        for k in FOLDS:
            for s in SEEDS:
                x = read_pred(RUNS / exp / f'{pre}_f{k}_s{s}', check_gid=False)
                if unit == 'material':                # duplicate groups; per structure every structure is its own MOF
                    x['group_id'] = x['mof_id'].map(GID)
                up[model, k, s] = x
    full, common = [], []
    for k in FOLDS:
        ids = set.intersection(*[set(d['mof_id']) for (m, kk, s), d in up.items() if kk == k])
        for (m, kk, s), d in up.items():
            if kk == k:
                base = dict(set=unit, model=m, fold=k, seed=s)
                full.append({**base, **both(d)})
                common.append({**base, **both(d[d['mof_id'].isin(ids)])})
    for name, rr in (('', full), ('common_set_', common)):
        r = pd.DataFrame(rr)
        r.to_csv(O / f'ungrouped/{unit}_{name}runs.csv', index=False, float_format='%.6f')
        sm = summarize(r, UCOLS, ('n_structures', 'n_materials'))
        sm.insert(0, 'set', unit)
        sm.to_csv(O / f'ungrouped/{unit}_{name}summary.csv', index=False, float_format='%.4f')

# ---------------- Tables 1 and 2 ----------------
COLS_T = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)')]
fm = R.groupby(['model', 'fold'])[[c for c, _ in COLS_T]].mean()
S = fm.groupby('model').agg(['mean', 'std'])
NS = fm.groupby('model').size()
cell = lambda m, c: f"{S.loc[m, (c, 'mean')]:.2f} ({S.loc[m, (c, 'std')]:.2f})"
T1 = ['GCCA', 'Mean', 'Gate', 'PMT', 'CGCNN', 'MOFormer', 'Descriptor RF']
pd.DataFrame([{'Model': lab(m), **{h: cell(m, c) for c, h in COLS_T}} for m in T1]).to_csv(O / 'tables/table1.csv', index=False)
T2 = [('GCCA', '✓✓✓✓'), ('w/o volume', '✓✓✓–'), ('w/o charge', '✓–✓✓'), ('w/o grid', '✓✓–✓'), ('Graph only', '✓✓––'),
      ('Graph only w/o charge', '✓–––'), ('w/o graph', '––✓✓'), ('Grid only', '––✓–')]
pd.DataFrame([{'Model': lab(m), **dict(zip(['Graph', 'Charge', 'Grid', 'Volume'], f)), **{h: cell(m, c) for c, h in COLS_T}}
              for m, f in T2]).to_csv(O / 'tables/table2.csv', index=False)
num = S.copy()
num.columns = [f'{c}_{s}' for c, s in num.columns]
num['n_splits'] = NS
num.round(4).to_csv(O / 'tables/table1_2_numeric.csv')
print(pd.read_csv(O / 'tables/table1.csv').to_string(index=False))
