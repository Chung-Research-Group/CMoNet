"""Stage B analysis: shared paths, run loaders and metrics (instruction 20, R59-2..R60; instruction 25: + Descriptor RF
(runs/rf), ungrouped benchmarks (runs/ungrouped_bench), time benchmarks (runs/time_bench), output gate FINAL2_END).

Everything the stage B analysis scripts need that differs from the instruction-11 (v3, classification) scripts:
  * data      : v3 noOMS 2,674 (stageB/data/labels_v3.csv, target_v3.csv); groups = CrystalNets groups_2676
                (stageB_input/grouping_cn/groups_2676/split_assignment_new.csv) restricted to the 2,674 structures
                (the 2 structures removed in v3 stay in that file only so that the paper groups form as before; they
                are dropped here, so group sizes count dataset structures only)
  * splits    : group cv5 = stageB_input/split_v2keep_cn/cv5_folds; ungrouped = split_other/ungrouped;
                time = split_other/time (as make_jobs_B_final.py)
  * runs      : stageB/runs/<exp>/<run>/ (a run counts as finished only when results.json AND test_predictions.csv exist)
  * score     : predicted log10 K_H (column log10_KH_pred) replaces the probability y_pred_proba;
                hard label: hydrophilic if score >= THR (THR = -3); true label: log10 K_H > THR (= y_true at -3, checked).
                For R59-4 another threshold can be passed; the true label AND the material unit (group_id, label) are
                then re-derived from log10_KH_true (relabel()).
  * outputs   : $STAGEB_OUT (set by run_all_B.sh: analysis/ or analysis/_partial/), one folder per item.
Missing runs are skipped with a printed note ('[skip] ...'); a split enters a split-wise statistic only when all 3 seeds
of that split exist (partial test); NB test uses 1/J + 0.2/0.7 with df J-1 (J = number of splits, 5 when complete)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

ROOT = legacy('')
REV = ROOT / 'revision'; PKG = ROOT / 'MEFNet_package'
B = REV / 'stageB'; I = REV / 'stageB_input'; RUNS = B / 'runs'; ANA = B / 'analysis'
ANA = B / 'analysis_gcca'   # instruction 28: GCCA main-model analysis (analysis/ = Mean-main, kept)
OUT = Path(os.environ.get('STAGEB_OUT', str(ANA)))
PARTIAL = os.environ.get('STAGEB_PARTIAL', '0') == '1'
THR = -3.0
SEEDS, FOLDS = (22, 32, 42), tuple(range(5))

LABF, TGTF = B / 'data/labels_v3.csv', B / 'data/target_v3.csv'
GRPF = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
CVD, UNGD, TIMED = I / 'split_v2keep_cn/cv5_folds', I / 'split_other/ungrouped', I / 'split_other/time'
GRPF_OMS = I / 'grouping_cn/groups_withOMS/split_assignment_new.csv'
DS_V3 = I / 'mefnet_v3_stageB_20261125/dataset'          # v3 dataset tables (5,132 withOMS / 2,674 noOMS)
MOFID_V3 = I / 'mefnet_v3_stageB_20261125/mofid/mofid_v3_noOMS.csv'

LAB = dict(pd.read_csv(LABF).values.tolist())
_t = pd.read_csv(TGTF); KH = dict(zip(_t.coreid, np.log10(_t['K_H(mmol/g) Pa)'].astype(float))))
assert set(LAB) == set(KH) and len(LAB) == 2674 and all((KH[m] > THR) == bool(l) for m, l in LAB.items())
GA = pd.read_csv(GRPF, usecols=['coreid', 'group_id', 'KH_Label_binary'])
GA = GA[GA.coreid.isin(LAB)].reset_index(drop=True); assert len(GA) == 2674
GID = dict(zip(GA.coreid, GA.group_id)); GSIZE = GA.group_id.value_counts()

# label -> (experiment folder, run prefix); order = Table 1 then Table 2
GROUP_MODELS = {
    'CMoNet (GCCA)': ('group', 'best_gcca'), 'CMoNet (Mean)': ('group', 'best_none'), 'CMoNet (Gate)': ('group', 'best_gate'),
    'PMTransformer': ('pmt', 'pmt'), 'CGCNN': ('cgcnn', 'cgcnn'), 'MOFormer': ('moformer', 'moformer'),
    'w/o volume': ('group', 'abl_novol_gcca'), 'w/o charge': ('group', 'abl_nochg_gcca'), 'w/o grid': ('group', 'abl_nogrid'),
    'Graph only': ('group', 'abl_graphonly'), 'Graph only w/o charge': ('group', 'abl_graphonly_nochg'),
    'w/o graph': ('group', 'abl_nograph'), 'Grid only': ('group', 'abl_gridonly'),
    'Descriptor RF': ('rf', 'rf'),
    'w/o volume (Mean)': ('group', 'abl_novol_mean'), 'w/o charge (Mean)': ('group', 'abl_nochg_mean')}   # instruction 28: Mean-fusion ablations kept as reference rows                      # instruction 25: stage B RF regression (stageB/code/rf_reg_B.py)
SHORT = {'CMoNet (Mean)': 'Mean', 'CMoNet (Gate)': 'Gate', 'CMoNet (GCCA)': 'GCCA', 'PMTransformer': 'PMT'}   # stats_cv5 names
T1 = ['CMoNet (GCCA)', 'CMoNet (Mean)', 'CMoNet (Gate)', 'PMTransformer', 'CGCNN', 'MOFormer']   # the 6 network models (R35, R40 as v3)
T1_RF = T1 + ['Descriptor RF']                                       # Table 1 with the RF row (main tables, make_tables, R21)
T2 = [('CMoNet (GCCA)', '✓✓✓✓'), ('w/o volume', '✓✓✓–'), ('w/o charge', '✓–✓✓'), ('w/o grid', '✓✓–✓'), ('Graph only', '✓✓––'),
      ('Graph only w/o charge', '✓–––'), ('w/o graph', '––✓✓'), ('Grid only', '––✓–')]
UNG_MODELS = {'CMoNet (GCCA)': ('ungrouped', 'ungrouped_best_gcca'),     # instruction 25: + ungrouped benchmarks
              'CGCNN': ('ungrouped_bench/cgcnn', 'cgcnn'), 'MOFormer': ('ungrouped_bench/moformer', 'moformer'),
              'PMTransformer': ('ungrouped_bench/pmt', 'pmt'), 'CMoNet (Mean)': ('ungrouped', 'ungrouped_best_none')}
R48_MODELS = {'Graph only, PACMAN': ('group', 'abl_graphonly'),
              'Graph only, element-mean charges': ('R48', 'graphonly_elemmean'),
              'Graph only, shuffled charges': ('R48', 'graphonly_shuffled'),
              'Graph only, EQeq charges': ('R48', 'graphonly_eqeq'),
              'Graph only w/o charge': ('group', 'abl_graphonly_nochg')}
TIME_MODELS = {'CMoNet (GCCA)': ('time', 'best_gcca'), 'Graph only (PACMAN)': ('time', 'abl_graphonly'),
               'Graph only w/o charge': ('time', 'abl_graphonly_nochg'), 'CGCNN': ('time_bench/cgcnn', 'cgcnn'),
               'PMTransformer': ('time_bench/pmt', 'pmt'), 'Descriptor RF': ('time_bench/rf', 'rf'), 'CMoNet (Mean)': ('time', 'best_none')}   # run = <prefix>_time_s<seed>
OMS_MODELS = {'CMoNet (GCCA)': 'best_gcca', 'Graph only': 'abl_graphonly', 'CMoNet (Mean)': 'best_none'}


def out_dir(item):
    d = OUT / item; d.mkdir(parents=True, exist_ok=True); return d


def done(d):
    d = Path(d); return (d / 'results.json').is_file() and (d / 'test_predictions.csv').is_file()


def relabel(d, thr=THR):
    """y_true at threshold thr from log10_KH_true (identical to the stored y_true at -3)."""
    if thr == THR:
        assert ((d.log10_KH_true > THR).astype(int) == d.y_true).all()
        return d
    return d.assign(y_true=(d.log10_KH_true > thr).astype(int))


def read_pred(d, thr=THR, check_gid=True):
    x = pd.read_csv(Path(d) / 'test_predictions.csv')
    assert not x.mof_id.duplicated().any(), d
    if check_gid:
        assert (x.mof_id.map(GID) == x.group_id).all(), f'group_id differs from groups_2676: {d}'
    x['score'] = x.log10_KH_pred
    return relabel(x, thr)


def collect(exp, prefix, folds=FOLDS, seeds=SEEDS, thr=THR, check_gid=True, label=None, quiet=False):
    """{(fold, seed): structure frame} of the finished runs <exp>/<prefix>_f<k>_s<seed>; missing ones are noted."""
    got, miss = {}, []
    for k in folds:
        for s in seeds:
            d = RUNS / exp / (f'{prefix}_f{k}_s{s}' if k is not None else f'{prefix}_s{s}')
            if done(d):
                got[(k, s)] = read_pred(d, thr, check_gid)
            else:
                miss.append(d.name)
    if miss and not quiet:
        print(f'[skip] {label or prefix}: {len(miss)} of {len(folds) * len(seeds)} runs not finished '
              f'({", ".join(miss[:6])}{" ..." if len(miss) > 6 else ""})')
    return got, miss


def complete_folds(got, seeds=SEEDS):
    return sorted({k for k, _ in got if all((k, s) in got for s in seeds)})


def mat(d):
    """material frame: (group_id, y_true), mean score and mean true log10 K_H."""
    return d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'score']].mean()


def metrics(y, s, t=None, thr=THR):
    """classification metrics of score s at thr (hydrophilic if s >= thr) + regression metrics vs true log10 K_H t."""
    y = np.asarray(y, int); s = np.asarray(s, float); yh = (s >= thr).astype(int)
    r = dict(n=len(y), auc=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan, acc=accuracy_score(y, yh),
             f1w=f1_score(y, yh, average='weighted'), mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh, zero_division=0),
             rec0=recall_score(1 - y, 1 - yh, zero_division=0), pred_hydrophilic_frac=float(yh.mean()))
    if t is not None:
        t = np.asarray(t, float); e = s - t
        r.update(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                 r2=float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), spearman=float(stats.spearmanr(t, s).correlation))
    return r


def mat_metrics(d, thr=THR):
    q = mat(d); return metrics(q.y_true, q.score, q.log10_KH_true, thr)


def nb(fa, fb, a='A', b='B'):
    """revision/code/stats_nb.nb (copy): fa, fb Series indexed by split; NB corrected t (1/J + 0.2/0.7, df J-1)."""
    d = (fa - fb).dropna(); J = len(d); mean = d.mean(); s2 = d.var(ddof=1) if J > 1 else np.nan
    se = np.sqrt((1 / J + 0.2 / 0.7) * s2) if J > 1 else np.nan
    t = mean / se if J > 1 and se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), df=J - 1) if J > 1 else np.nan
    q = stats.t.ppf(0.975, df=J - 1) if J > 1 else np.nan
    return dict(A=a, B=b, **{f'diff_fold{k}': float(v) for k, v in d.items()}, mean_A=float(fa.mean()), mean_B=float(fb.mean()),
                mean_diff=float(mean), n_A_better=f'{int((d > 0).sum())}/{J}', nb_t=float(t), nb_df=J - 1, nb_p=float(p),
                ci95_lo=float(mean - q * se), ci95_hi=float(mean + q * se), n_splits=J)


def auc_fast(y, s):
    r = stats.rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_boot(PA, PB, B=10000, seed=0):
    """stageA analyze_A.cluster_boot (copy; only the common-material restriction added): A - B ROC-AUC, fold-cluster
    bootstrap. PA / PB: material scores per (fold, seed, g, y_true). Splits resampled with replacement, materials inside
    each drawn split with replacement (same draw for both models); per seed AUC, seed mean, mean over drawn splits.
    Only splits present in both and materials present in both (common=True) are used."""
    rng = np.random.default_rng(seed); folds = sorted(set(PA.fold) & set(PB.fold))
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
            a, b, y = keyed[k]; j = rng.integers(0, len(y), len(y))
            while y[j].min() == y[j].max():
                j = rng.integers(0, len(y), len(y))
            ds.append(np.mean([auc_fast(y[j], a[j, c]) for c in range(a.shape[1])]) -
                      np.mean([auc_fast(y[j], b[j, c]) for c in range(b.shape[1])]))
        out[i] = np.mean(ds)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def mat_scores(got, folds=None):
    """material scores per (fold, seed, g, y_true) for cluster_boot, restricted to the given folds."""
    rows = []
    for (k, s), d in got.items():
        if folds is None or k in folds:
            rows.append(mat(d).rename(columns={'group_id': 'g'}).assign(fold=k, seed=s))
    return pd.concat(rows, ignore_index=True) if rows else None


def split_json(k):
    return json.loads((CVD / f'split_fold{k}.json').read_text())
