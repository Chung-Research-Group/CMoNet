"""Paths, run loaders, metrics and tests shared by the analysis scripts of this folder.

Data: the 2,674 structures (data/labels.csv, data/target.csv) and their duplicate groups (data/groups/groups.csv).
Runs: results/runs/regression/<experiment>/<run>/ (a run counts only when results.json and test_predictions.csv exist).
Score: the predicted log10 K_H (column log10_KH_pred); a structure is classified as hydrophilic when the score >= -3.
MOF (evaluation unit, "material"): a (group_id, y_true) pair; its score is the mean over its structures.
Outputs: analysis/<topic>/<item>/ (or $ANALYSIS_OUT/<topic>/<item>/ when that variable is set, e.g. to compare with the stored files).
NB test: corrected resampled t-test over the J split averages, variance factor 1/J + 0.2/0.7, df J - 1.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents if (p / '.cmonet_root').exists()))
DATA = ROOT / 'data'
RUNS = ROOT / 'results/runs/regression'
OUT = Path(os.environ.get('ANALYSIS_OUT', str(ROOT / 'analysis')))
PR = OUT / 'main_results/predictions'   # long tables of test predictions (main_results/predictions/make_predictions.py)
THR = -3.0
SEEDS, FOLDS = (22, 32, 42), tuple(range(5))

LABF, TGTF = DATA / 'labels.csv', DATA / 'target.csv'
GRPF, GRPF_OMS = DATA / 'groups/groups.csv', DATA / 'groups/withOMS/groups.csv'
CVD = DATA / 'splits/split_group/cv5_folds'
UNGD, TIMED = DATA / 'splits/split_other/ungrouped', DATA / 'splits/split_other/time'
DS = DATA / 'filtered/dataset'
MOFID = DATA / 'filtered/mofid.csv'

LAB = dict(pd.read_csv(LABF).values.tolist())
_t = pd.read_csv(TGTF)
KH = dict(zip(_t.coreid, np.log10(_t['K_H(mmol/g) Pa)'].astype(float))))
assert set(LAB) == set(KH) and len(LAB) == 2674 and all((KH[m] > THR) == bool(lab) for m, lab in LAB.items())
GA = pd.read_csv(GRPF, usecols=['coreid', 'group_id', 'KH_Label_binary'])
assert len(GA) == 2674 and set(GA.coreid) == set(LAB)
GID = dict(zip(GA.coreid, GA.group_id))
GSIZE = GA.group_id.value_counts()

# model -> (experiment folder, run prefix); order = Table 1, then Table 2, then the mean-pooling ablations
GROUP_MODELS = {
    'CMoNet (GCCA)': ('group', 'best_gcca'), 'CMoNet (Mean)': ('group', 'best_none'), 'CMoNet (Gate)': ('group', 'best_gate'),
    'PMTransformer': ('pmt', 'pmt'), 'CGCNN': ('cgcnn', 'cgcnn'), 'MOFormer': ('moformer', 'moformer'),
    'w/o volume': ('group', 'abl_novol_gcca'), 'w/o charge': ('group', 'abl_nochg_gcca'), 'w/o grid': ('group', 'abl_nogrid'),
    'Graph only': ('group', 'abl_graphonly'), 'Graph only w/o charge': ('group', 'abl_graphonly_nochg'),
    'w/o graph': ('group', 'abl_nograph'), 'Grid only': ('group', 'abl_gridonly'),
    'Descriptor RF': ('rf', 'rf'),
    'w/o volume (Mean)': ('group', 'abl_novol_mean'), 'w/o charge (Mean)': ('group', 'abl_nochg_mean')}
SHORT = {'CMoNet (Mean)': 'Mean', 'CMoNet (Gate)': 'Gate', 'CMoNet (GCCA)': 'GCCA', 'PMTransformer': 'PMT'}
T1 = ['CMoNet (GCCA)', 'CMoNet (Mean)', 'CMoNet (Gate)', 'PMTransformer', 'CGCNN', 'MOFormer']   # the network models of Table 1
T1_RF = T1 + ['Descriptor RF']
T2 = [('CMoNet (GCCA)', '✓✓✓✓'), ('w/o volume', '✓✓✓–'), ('w/o charge', '✓–✓✓'), ('w/o grid', '✓✓–✓'), ('Graph only', '✓✓––'),
      ('Graph only w/o charge', '✓–––'), ('w/o graph', '––✓✓'), ('Grid only', '––✓–')]   # inputs: graph, charge, grid, volume
UNG_MODELS = {'CMoNet (GCCA)': ('ungrouped', 'ungrouped_best_gcca'),
              'CGCNN': ('ungrouped_bench/cgcnn', 'cgcnn'), 'MOFormer': ('ungrouped_bench/moformer', 'moformer'),
              'PMTransformer': ('ungrouped_bench/pmt', 'pmt'), 'CMoNet (Mean)': ('ungrouped', 'ungrouped_best_none')}
CHARGE_MODELS = {'Graph only, PACMAN': ('group', 'abl_graphonly'),
                 'Graph only, element-mean charges': ('charge_controls', 'graphonly_elemmean'),
                 'Graph only, shuffled charges': ('charge_controls', 'graphonly_shuffled'),
                 'Graph only, EQeq charges': ('charge_controls', 'graphonly_eqeq'),
                 'Graph only w/o charge': ('group', 'abl_graphonly_nochg')}
TIME_MODELS = {'CMoNet (GCCA)': ('time', 'best_gcca'), 'Graph only (PACMAN)': ('time', 'abl_graphonly'),
               'Graph only w/o charge': ('time', 'abl_graphonly_nochg'), 'CGCNN': ('time_bench/cgcnn', 'cgcnn'),
               'PMTransformer': ('time_bench/pmt', 'pmt'), 'Descriptor RF': ('time_bench/rf', 'rf'),
               'CMoNet (Mean)': ('time', 'best_none')}   # run = <prefix>_time_s<seed>
OMS_MODELS = {'CMoNet (GCCA)': 'best_gcca', 'Graph only': 'abl_graphonly', 'CMoNet (Mean)': 'best_none'}


def out_dir(item):
    """Output folder of one analysis."""
    d = OUT / item
    d.mkdir(parents=True, exist_ok=True)
    return d


def done(d):
    """True if the run folder holds its results and test predictions."""
    d = Path(d)
    return (d / 'results.json').is_file() and (d / 'test_predictions.csv').is_file()


def relabel(d, thr=THR):
    """Class at threshold thr from the true log10 K_H (identical to the stored y_true at -3)."""
    if thr == THR:
        assert ((d.log10_KH_true > THR).astype(int) == d.y_true).all()
        return d
    return d.assign(y_true=(d.log10_KH_true > thr).astype(int))


def read_pred(d, thr=THR, check_gid=True):
    """Test predictions of one run with the score column."""
    x = pd.read_csv(Path(d) / 'test_predictions.csv')
    assert not x.mof_id.duplicated().any(), d
    if check_gid:
        assert (x.mof_id.map(GID) == x.group_id).all(), f'group_id differs from data/groups/groups.csv: {d}'
    x['score'] = x.log10_KH_pred
    return relabel(x, thr)


def collect(exp, prefix, folds=FOLDS, seeds=SEEDS, thr=THR, check_gid=True, label=None, quiet=False):
    """{(fold, seed): predictions} of the runs <exp>/<prefix>_f<k>_s<seed>; missing runs are reported."""
    got, miss = {}, []
    for k in folds:
        for s in seeds:
            d = RUNS / exp / (f'{prefix}_f{k}_s{s}' if k is not None else f'{prefix}_s{s}')
            if done(d):
                got[(k, s)] = read_pred(d, thr, check_gid)
            else:
                miss.append(d.name)
    if miss and not quiet:
        print(f'[skip] {label or prefix}: {len(miss)} of {len(folds) * len(seeds)} runs missing '
              f'({", ".join(miss[:6])}{" ..." if len(miss) > 6 else ""})')
    return got, miss


def complete_folds(got, seeds=SEEDS):
    """Splits with all seeds."""
    return sorted({k for k, _ in got if all((k, s) in got for s in seeds)})


def mat(d):
    """MOF frame: (group_id, y_true), mean score and mean true log10 K_H."""
    return d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'score']].mean()


def metrics(y, s, t=None, thr=THR):
    """Classification metrics of the score at thr (hydrophilic if s >= thr) and regression metrics against t."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    yh = (s >= thr).astype(int)
    r = dict(n=len(y), auc=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan, acc=accuracy_score(y, yh),
             f1w=f1_score(y, yh, average='weighted'), mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh, zero_division=0),
             rec0=recall_score(1 - y, 1 - yh, zero_division=0), pred_hydrophilic_frac=float(yh.mean()))
    if t is not None:
        t = np.asarray(t, float)
        e = s - t
        r.update(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                 r2=float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), spearman=float(stats.spearmanr(t, s).correlation))
    return r


def mat_metrics(d, thr=THR):
    """Metrics per MOF of one run."""
    q = mat(d)
    return metrics(q.y_true, q.score, q.log10_KH_true, thr)


def nb(fa, fb, a='A', b='B'):
    """Corrected resampled t-test of two Series of split averages (indexed by split)."""
    d = (fa - fb).dropna()
    J = len(d)
    mean = d.mean()
    s2 = d.var(ddof=1) if J > 1 else np.nan
    se = np.sqrt((1 / J + 0.2 / 0.7) * s2) if J > 1 else np.nan
    t = mean / se if J > 1 and se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), df=J - 1) if J > 1 else np.nan
    q = stats.t.ppf(0.975, df=J - 1) if J > 1 else np.nan
    return dict(A=a, B=b, **{f'diff_fold{k}': float(v) for k, v in d.items()}, mean_A=float(fa.mean()), mean_B=float(fb.mean()),
                mean_diff=float(mean), n_A_better=f'{int((d > 0).sum())}/{J}', nb_t=float(t), nb_df=J - 1, nb_p=float(p),
                ci95_lo=float(mean - q * se), ci95_hi=float(mean + q * se), n_splits=J)


def auc_fast(y, s):
    """ROC-AUC from ranks."""
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_boot(PA, PB, B=10000, seed=0):
    """95% interval of the difference in ROC-AUC (A - B) by a hierarchical bootstrap: splits are drawn with replacement,
    then MOFs within each drawn split (the same draw for both models); per seed ROC-AUC, mean over seeds, mean over the
    drawn splits. PA, PB: MOF scores per (fold, seed, g, y_true); only splits and MOFs present in both are used."""
    rng = np.random.default_rng(seed)
    folds = sorted(set(PA.fold) & set(PB.fold))
    keyed = {}
    for k in folds:
        a = PA[PA.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        b = PB[PB.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        idx = a.index.intersection(b.index)
        keyed[k] = (a.loc[idx].values, b.loc[idx].values, idx.get_level_values('y_true').values.astype(int))
    out = np.empty(B)
    for i in range(B):
        ds = []
        for k in rng.choice(folds, size=len(folds), replace=True):
            a, b, y = keyed[k]
            j = rng.integers(0, len(y), len(y))
            while y[j].min() == y[j].max():
                j = rng.integers(0, len(y), len(y))
            ds.append(np.mean([auc_fast(y[j], a[j, c]) for c in range(a.shape[1])]) -
                      np.mean([auc_fast(y[j], b[j, c]) for c in range(b.shape[1])]))
        out[i] = np.mean(ds)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_metrics(PA, PB, ta, tb, B=2000, seed=0):
    """95% intervals of A - B for ROC-AUC, accuracy, MCC and recall (hydrophilic) by the bootstrap over splits and MOFs
    (as cluster_boot; class thresholds ta and tb). PA, PB: MOF scores per (fold, seed, g, y_true)."""
    rng = np.random.default_rng(seed)
    folds = sorted(set(PA.fold) & set(PB.fold))
    keyed = {}
    for k in folds:
        a = PA[PA.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        b = PB[PB.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        idx = a.index.intersection(b.index)
        keyed[k] = (a.loc[idx].values, b.loc[idx].values, idx.get_level_values('y_true').values.astype(int))

    def m4(y, S, t):
        """Seed mean of ROC-AUC, accuracy, MCC and recall."""
        out = []
        for c in range(S.shape[1]):
            s = S[:, c]
            yh = (s >= t).astype(int)
            tp = int(((yh == 1) & (y == 1)).sum())
            tn = int(((yh == 0) & (y == 0)).sum())
            fp = int(((yh == 1) & (y == 0)).sum())
            fn = int(((yh == 0) & (y == 1)).sum())
            den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            out.append([auc_fast(y, s), (tp + tn) / len(y), (tp * tn - fp * fn) / den if den > 0 else 0.0, tp / (tp + fn)])
        return np.mean(out, axis=0)

    res = np.empty((B, 4))
    for i in range(B):
        ds = []
        for k in rng.choice(folds, size=len(folds), replace=True):
            a, b, y = keyed[k]
            j = rng.integers(0, len(y), len(y))
            while y[j].min() == y[j].max():
                j = rng.integers(0, len(y), len(y))
            ds.append(m4(y[j], a[j], ta) - m4(y[j], b[j], tb))
        res[i] = np.mean(ds, axis=0)
    return {c: (float(np.percentile(res[:, n], 2.5)), float(np.percentile(res[:, n], 97.5)))
            for n, c in enumerate(['auc', 'acc', 'mcc', 'rec1'])}


def mat_scores(got, folds=None):
    """MOF scores per (fold, seed, g, y_true) for cluster_boot, restricted to the given splits."""
    rows = []
    for (k, s), d in got.items():
        if folds is None or k in folds:
            rows.append(mat(d).rename(columns={'group_id': 'g'}).assign(fold=k, seed=s))
    return pd.concat(rows, ignore_index=True) if rows else None


def split_json(k):
    """Grouped split k."""
    return json.loads((CVD / f'split_fold{k}.json').read_text())
