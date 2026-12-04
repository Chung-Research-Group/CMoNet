#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/stats_cv5.py (itself the 작업 지시 6 copy of
MEFNet_package/code/6_analysis/stats_cv5.py). Changes, everything else unchanged (same pairs order, same rng(0) stream
for the pooled bootstrap, same fold-cluster bootstrap with rng(0) per comparison, same NB test):
  * input: ../predictions/predictions_{group_cv,ungrouped}.csv of the stage B regression runs (instead of globbing
    pkg_v3 run folders); column 'score' = predicted log10 K_H replaces y_pred_proba (ranks -> ROC-AUC unchanged in
    meaning); hard call score >= -3 instead of p >= 0.5 (fast(): THR); material = (groups_2676 group_id, y_true)
  * names: the stage B MOFormer runs are 'moformer' (original regression head), not 'moformer_orig'
  * pairs with a model that has no finished run are skipped with a note; fold-wise statistics use the splits where
    both models have all 3 seeds (5 when training is complete; NB uses 1/J + 0.2/0.7, df J-1)
  * section 3.4 (random vs group): Mean, CGCNN, PMT, MOFormer (instruction 25: ungrouped benchmarks runs/ungrouped_bench);
    models without ungrouped runs are skipped
  * output: $STAGEB_OUT/main_comparison/analysis]
Original notes: p_t_fold = NB-corrected t-test on the split differences of seed means; fc_ci = fold-cluster bootstrap
95% CI (splits, then materials inside each drawn split, same draw for A, B and all seeds; 2,000 draws); pooled
bootstrap over materials and seeds (2,000 draws); McNemar on seed-averaged scores.
Material = (group_id, y_true). AUC compared fold-wise (fold-specific models), accuracy/MCC pooled OOF."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT, THR, SHORT, GROUP_MODELS   # noqa: E402

PR = OUT / 'predictions'
OUTD = OUT / 'main_comparison/analysis'; os.makedirs(OUTD, exist_ok=True)
OUT = str(OUTD)
NAME = {m: SHORT.get(m, m) for m in GROUP_MODELS}
M = ['acc', 'auc', 'mcc', 'rec1', 'f1w']
rng = np.random.default_rng(0)


def load(f, unit, tag=''):
    P = pd.read_csv(f).rename(columns={'split': 'fold', 'group_id': 'g'})
    P['model'] = P.model.map(lambda m: NAME.get(m, m)) + tag
    if unit == 'material':
        P = P.groupby(['model', 'fold', 'seed', 'g', 'y_true'], as_index=False)['score'].mean()
        P['key'] = P.g.astype(str) + '_' + P.y_true.astype(str)
    else:
        P['key'] = P.mof_id
    return P[['model', 'fold', 'seed', 'key', 'y_true', 'score']]


def nb(d):
    d = np.asarray(d, float); J = len(d)
    if J < 2:
        return np.nan, np.nan, np.nan
    se = np.sqrt((1 / J + 0.2 / 0.7) * d.var(ddof=1)); m = d.mean(); T975 = stats.t.ppf(0.975, J - 1)
    p = 2 * stats.t.sf(abs(m / se), J - 1) if se > 0 else (0.0 if m != 0 else 1.0)
    return p, m - T975 * se, m + T975 * se


def full_folds(P, m):
    c = P[P.model == m].groupby('fold').seed.nunique(); return set(c[c == 3].index)


def fold_cluster(P, a, b, keys, folds, B=2000):
    rg = np.random.default_rng(0); blocks = []
    for f in sorted(folds):
        Q = P[P.model.isin([a, b]) & (P.fold == f) & P.key.isin(keys)]
        W = Q.pivot_table(index=['key', 'y_true'], columns=['model', 'seed'], values='score').dropna()
        seeds = sorted(set(s for m, s in W.columns if m == a) & set(s for m, s in W.columns if m == b))
        blocks.append((W.index.get_level_values('y_true').values, W[[(a, s) for s in seeds]].values, W[[(b, s) for s in seeds]].values))
    def stat(bl, ix):
        y, Am, Bm = bl
        return np.mean([fast(y[ix], Am[ix, i]) - fast(y[ix], Bm[ix, i]) for i in range(Am.shape[1])], axis=0)
    boot = np.empty((B, 5))
    for t in range(B):
        ks = rg.integers(0, len(blocks), len(blocks))
        boot[t] = np.mean([stat(blocks[k], rg.integers(0, len(blocks[k][0]), len(blocks[k][0]))) for k in ks], axis=0)
    return np.percentile(boot, [2.5, 97.5], axis=0)


def fast(y, p):
    y = np.asarray(y); p = np.asarray(p); yh = p >= THR
    tp = (yh & (y == 1)).sum(); tn = (~yh & (y == 0)).sum(); fp = (yh & (y == 0)).sum(); fn = (~yh & (y == 1)).sum()
    acc = (tp + tn) / len(y); den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0; rec1 = tp / (tp + fn) if tp + fn else 0.0
    r = stats.rankdata(p); n1 = (y == 1).sum(); n0 = len(y) - n1
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    p1 = tp / (tp + fp) if tp + fp else 0; f11 = 2 * p1 * rec1 / (p1 + rec1) if p1 + rec1 else 0
    r0 = tn / (tn + fp) if tn + fp else 0; p0 = tn / (tn + fn) if tn + fn else 0; f10 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0
    return np.array([acc, auc, mcc, rec1, (n1 * f11 + n0 * f10) / len(y)])


def per_run(P):
    return pd.DataFrame([dict(model=m, fold=f, seed=s, n=len(g), **dict(zip(M, fast(g.y_true, g.score))))
                         for (m, f, s), g in P.groupby(['model', 'fold', 'seed'])])


def summary(R):
    fm = R.groupby(['model', 'fold'])[M].mean()
    return fm.groupby('model').agg(['mean', 'std'])


def compare(P, a, b, B=2000, label='', pooled_dedup=False, fc=True):
    """pooled_dedup: random CV material keys can occur in several folds; average per key within seed first."""
    folds = full_folds(P, a) & full_folds(P, b)
    if not folds:
        print(f'[skip] {label}: {a} vs {b}: no split with all 3 seeds of both'); return []
    P = P[P.fold.isin(folds)]
    Q = P[P.model.isin([a, b])]
    if pooled_dedup:
        Q = Q.groupby(['model', 'seed', 'key', 'y_true'], as_index=False)['score'].mean()
    W = Q.pivot_table(index=['key', 'y_true'], columns=['model', 'seed'], values='score')
    seeds = sorted(set(s for m, s in W.columns if m == a) & set(s for m, s in W.columns if m == b))
    sub = W[[(a, s) for s in seeds] + [(b, s) for s in seeds]].dropna()
    y = sub.index.get_level_values('y_true').values
    Am = sub[[(a, s) for s in seeds]].values; Bm = sub[[(b, s) for s in seeds]].values
    obs = np.mean([fast(y, Am[:, i]) - fast(y, Bm[:, i]) for i in range(len(seeds))], axis=0)
    boot = np.empty((B, 5))
    for t in range(B):
        ix = rng.integers(0, len(y), len(y)); sx = rng.integers(0, len(seeds), len(seeds))
        boot[t] = np.mean([fast(y[ix], Am[ix, i]) - fast(y[ix], Bm[ix, i]) for i in sx], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    pb = np.minimum(1, 2 * np.minimum((boot <= 0).mean(0), (boot >= 0).mean(0)))
    keys = set(sub.index.get_level_values('key'))
    ra = per_run(P[(P.model == a) & P.key.isin(keys)]); rb = per_run(P[(P.model == b) & P.key.isin(keys)])
    j = ra.merge(rb, on=['fold', 'seed'], suffixes=('_a', '_b'))
    ca = (Am.mean(1) >= THR) == (y == 1); cb = (Bm.mean(1) >= THR) == (y == 1)
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p_mc = stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0
    fcl, fch = fold_cluster(P, a, b, keys, folds) if fc else (np.full(5, np.nan), np.full(5, np.nan))
    out = []
    for i, k in enumerate(M):
        da = j.groupby('fold')[k + '_a'].mean(); db = j.groupby('fold')[k + '_b'].mean()
        dfold = (da - db).values
        out.append(dict(set=label, A=a, B=b, metric=k, n=len(y), n_splits=len(dfold), fold_mean_a=da.mean(), fold_mean_b=db.mean(),
                        diff_fold=dfold.mean(), fold_wins=f"{(dfold > 0).sum()}/{len(dfold)}",
                        p_t_fold=nb(dfold)[0], nb_ci_lo=nb(dfold)[1], nb_ci_hi=nb(dfold)[2],
                        p_t_fold_uncorrected=stats.ttest_1samp(dfold, 0).pvalue if len(dfold) > 1 else np.nan,
                        fc_ci_lo=fcl[i], fc_ci_hi=fch[i],
                        diff_pooled=obs[i], ci_lo=lo[i], ci_hi=hi[i], p_boot=pb[i],
                        mcnemar=f"{n10} vs {n01}, p={p_mc:.3g}" if k == 'acc' else ''))
    return out


# ---------------- nested (main) ----------------
P = load(PR / 'predictions_group_cv.csv', 'material')
R = per_run(P); R.to_csv(os.path.join(OUT, 'nested_per_run.csv'), index=False)
S = summary(R); S.round(4).to_csv(os.path.join(OUT, 'nested_summary.csv'))
calib = P.assign(pred1=P.score >= THR).groupby(['model', 'fold', 'seed']).pred1.mean().groupby('model').agg(['min', 'max'])
calib.round(3).to_csv(os.path.join(OUT, 'nested_pred_hydrophilic_fraction.csv'))
pairs = [('GCCA', 'CGCNN'), ('Gate', 'CGCNN'), ('Mean', 'CGCNN'), ('Mean', 'Gate'), ('GCCA', 'Mean'),
         ('GCCA', 'PMT'), ('GCCA', 'MOFormer'), ('PMT', 'CGCNN'),
         ('GCCA', 'w/o charge'), ('Graph only', 'Graph only w/o charge'), ('GCCA', 'Graph only w/o charge'),
         ('w/o charge', 'CGCNN'), ('Graph only', 'CGCNN'), ('Graph only w/o charge', 'CGCNN'),
         ('GCCA', 'w/o volume'), ('GCCA', 'w/o grid'), ('GCCA', 'Graph only'), ('GCCA', 'w/o graph'), ('GCCA', 'Grid only'),
         ('GCCA', 'Gate'), ('w/o graph', 'Grid only')]
have = set(P.model)
for a, b in pairs:
    if a not in have or b not in have:
        print(f'[skip] pair {a} vs {b}: {"/".join(x for x in (a, b) if x not in have)} has no finished run')
T = pd.DataFrame([r for a, b in pairs if a in have and b in have for r in compare(P, a, b, label='nested')])
T.to_csv(os.path.join(OUT, 'nested_paired.csv'), index=False)

# ---------------- 3.4: random (no group) vs group, same per-fold hyperparameters (stage B: Mean only) ----------------
rows, sums = [], []
if (PR / 'predictions_ungrouped.csv').exists():
    for unit in ('structure', 'material'):
        G = load(PR / 'predictions_group_cv.csv', unit, ' | group'); G = G[G.model.str.split(' | ', regex=False).str[0].isin(['GCCA', 'CGCNN', 'PMT', 'MOFormer'])]
        Rn = load(PR / 'predictions_ungrouped.csv', unit, ' | random')
        Q = pd.concat([G, Rn], ignore_index=True)
        SQ = summary(per_run(Q)); SQ.round(4).to_csv(os.path.join(OUT, f'split34_summary_{unit}.csv')); sums.append((unit, SQ))
        for m in ['GCCA', 'CGCNN', 'PMT', 'MOFormer']:
            if f'{m} | random' in set(Q.model) and f'{m} | group' in set(Q.model):
                rows += compare(Q, m + ' | random', m + ' | group', label=unit, pooled_dedup=(unit == 'material'), fc=False)
            else:
                print(f'[skip] 3.4 {unit}: {m} (no ungrouped or no group run in stage B)')
else:
    print('[skip] 3.4: no ungrouped predictions')
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'split34_paired.csv'), index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
print(S[[(k, s) for k in ['acc', 'auc', 'mcc', 'rec1'] for s in ['mean', 'std']]].round(4).sort_values(('auc', 'mean'), ascending=False))
print(calib)
cols = ['A', 'B', 'metric', 'n', 'n_splits', 'diff_fold', 'fold_wins', 'p_t_fold', 'p_t_fold_uncorrected', 'fc_ci_lo', 'fc_ci_hi', 'diff_pooled', 'ci_lo', 'ci_hi', 'p_boot', 'mcnemar']
if len(T):
    print(T[T.metric.isin(['acc', 'auc', 'mcc', 'rec1'])][cols].round(4).to_string(index=False))
for u, SQ in sums:
    print(u); print(SQ[[('acc', 'mean'), ('auc', 'mean'), ('auc', 'std'), ('mcc', 'mean')]].round(4))
if rows:
    print(pd.DataFrame(rows)[lambda d: d.metric.isin(['acc', 'auc', 'mcc'])][['set'] + cols].round(4).to_string(index=False))
