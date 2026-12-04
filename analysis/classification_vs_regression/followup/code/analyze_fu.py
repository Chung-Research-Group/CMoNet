# [Instruction 35 follow-up copy, made by followup/code/make_analyze_fu.py]
#!/usr/bin/env python3
"""Instruction 35: classification (v3 2,674, retuned, instr35/runs) vs stage B regression (stageB/runs), same splits and
test structures. Loaders / material unit / metrics / NB test from stageB/analysis_gcca/common_B.py (imported, not changed):
  material = (group_id, y_true), score = mean over its structures; per run metrics -> seed mean per split -> mean (SD, ddof 1).
  classification: score = P(hydrophilic), hydrophilic if >= 0.5; regression: score = predicted log10 K_H, hydrophilic if >= -3.
  NB: common_B.nb on the 5 split values (1/J + 0.2/0.7, df 4).
  bootstrap: fold-cluster as common_B.cluster_boot (splits with replacement, then materials inside each drawn split, same
  draw for both models, all seeds, seed mean, mean over drawn splits), B = 2000, rng 0, materials present in both.
  --check_reg : regression re-aggregation vs stageB/analysis_gcca/summary_tables/per_split.csv (stop if different)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
import common_B as C
from sklearn.metrics import matthews_corrcoef
import os
FU = legacy('revision/stageB_final_gcca/instr35/followup'); H = FU / 'analysis'; RUNS = FU / 'runs_merged'; H.mkdir(exist_ok=True)   # follow-up
MODELS = [  # label, regression (exp, prefix), classification prefix in instr35/runs
    ('CMoNet (GCCA)', ('group', 'best_gcca'), 'best_gcca'), ('CMoNet (Mean)', ('group', 'best_none'), 'best_none'),
    ('CMoNet (Gate)', ('group', 'best_gate'), 'best_gate'), ('PMTransformer', ('pmt', 'pmt'), 'pmt'),
    ('CGCNN', ('cgcnn', 'cgcnn'), 'cgcnn'), ('MOFormer', ('moformer', 'moformer'), 'moformer'),
    ('w/o volume (Mean)', ('group', 'abl_novol_mean'), 'abl_novol_mean'), ('w/o charge (Mean)', ('group', 'abl_nochg_mean'), 'abl_nochg_mean'),
    ('w/o grid', ('group', 'abl_nogrid'), 'abl_nogrid'), ('Graph only', ('group', 'abl_graphonly'), 'abl_graphonly'),
    ('Graph only w/o charge', ('group', 'abl_graphonly_nochg'), 'abl_graphonly_nochg'), ('w/o graph', ('group', 'abl_nograph'), 'abl_nograph'),
    ('Grid only', ('group', 'abl_gridonly'), 'abl_gridonly')]
MET = ['auc', 'acc', 'mcc', 'rec1']; NAME = {'auc': 'ROC-AUC', 'acc': 'Accuracy', 'mcc': 'MCC', 'rec1': 'Recall (hydrophilic)'}
THR = {'cls': 0.5, 'reg': -3.0}


def read_cls(d):
    x = pd.read_csv(d / 'test_predictions.csv'); assert not x.mof_id.duplicated().any(), d
    assert (x.mof_id.map(C.GID) == x.group_id).all(), f'group_id differs from groups_2676: {d}'
    assert (x.mof_id.map(C.LAB) == x.y_true).all(), d
    return x.assign(score=x.y_pred_proba, log10_KH_true=x.mof_id.map(C.KH))


def collect_cls(prefix):
    got, miss = {}, []
    for k in C.FOLDS:
        for s in C.SEEDS:
            d = RUNS / f'{prefix}_f{k}_s{s}'
            if C.done(d):
                got[(k, s)] = read_cls(d)
            else:
                miss.append(d.name)
    return got, miss


def run_rows(label, task, got):
    rows = []
    for (k, s), d in sorted(got.items()):
        q = C.mat(d); m = C.metrics(q.y_true, q.score, None, thr=THR[task])
        rows.append(dict(model=label, task=task, split=k, seed=s, n_structures=len(d), n_materials=len(q), **{c: m[c] for c in MET}))
    return rows


def boot(PA, PB, ta, tb, B=2000, seed=0):
    """fold-cluster bootstrap of A - B for the 4 metrics (common_B.cluster_boot generalised to thresholded metrics)."""
    rng = np.random.default_rng(seed); folds = sorted(set(PA.fold) & set(PB.fold)); keyed = {}
    for k in folds:
        a = PA[PA.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        b = PB[PB.fold == k].pivot_table(index=['g', 'y_true'], columns='seed', values='score')
        idx = a.index.intersection(b.index)
        keyed[k] = (a.loc[idx].values, b.loc[idx].values, idx.get_level_values('y_true').values.astype(int))

    def m4(y, S, t):
        out = []
        for c in range(S.shape[1]):
            s = S[:, c]; yh = (s >= t).astype(int)
            tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum()); fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
            den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            out.append([C.auc_fast(y, s), (tp + tn) / len(y), (tp * tn - fp * fn) / den if den > 0 else 0.0, tp / (tp + fn)])
        return np.mean(out, axis=0)
    res = np.empty((B, 4))
    for i in range(B):
        ds = []
        for k in rng.choice(folds, size=len(folds), replace=True):
            a, b, y = keyed[k]; j = rng.integers(0, len(y), len(y))
            while y[j].min() == y[j].max():
                j = rng.integers(0, len(y), len(y))
            ds.append(m4(y[j], a[j], ta) - m4(y[j], b[j], tb))
        res[i] = np.mean(ds, axis=0)
    return {c: (float(np.percentile(res[:, n], 2.5)), float(np.percentile(res[:, n], 97.5))) for n, c in enumerate(MET)}


def check_reg():
    ref = pd.read_csv(Path(C.ANA) / 'summary_tables/per_split.csv'); bad = []
    for label, (exp, pre), _ in MODELS:
        got, miss = C.collect(exp, pre, quiet=True); assert not miss, (label, miss)
        R = pd.DataFrame(run_rows(label, 'reg', got)).groupby('split')[MET].mean()
        rr = ref[ref.model == label].set_index('fold')
        for c in MET:
            dmax = float(np.abs(R[c].values - rr.loc[R.index, c].values).max())
            if dmax > 1e-6:
                bad.append((label, c, dmax))
        print(f'{label:24s} reg AUC {R.auc.mean():.3f} ({R.auc.std(ddof=1):.3f})  max |diff| vs stored per_split: '
              f'{max(abs(R[c].values - rr.loc[R.index, c].values).max() for c in MET):.2e}')
    return bad


if __name__ == '__main__':
    if '--check_reg' in sys.argv:
        bad = check_reg(); print('MISMATCH' if bad else 'regression re-aggregation = stored values (all 13 models, 4 metrics, 5 splits)', bad)
        sys.exit(1 if bad else 0)
    _old = C.ANA / 'R59_5b_common2609/table_R59_5b.csv'   # [release] earlier classification version (2,611) not released: comparison skipped
    old = pd.read_csv(_old).set_index('model') if _old.exists() else pd.DataFrame().rename_axis('model')
    PR, PS, T, O, NOTE = [], [], [], [], []
    import json as _j
    STOPPED = {}   # follow-up: stop rule from the choice files (base < 100 COMPLETE or R28 < 50 COMPLETE)
    S2M = {'T1_none': ['CMoNet (Mean)', 'w/o volume (Mean)'], 'T2_gcca': ['CMoNet (GCCA)'], 'T3_gate': ['CMoNet (Gate)'],
           'T4_nogrid': ['w/o grid', 'Graph only'], 'T5_nograph': ['w/o graph', 'Grid only'], 'T6_nochg_mean': ['w/o charge (Mean)'],
           'T7_graphonly_nochg': ['Graph only w/o charge'], 'C_cgcnn': ['CGCNN']}
    for t, ms in S2M.items():
        for k in range(5):
            ch = _j.load(open(FU / f'tuning/choice/tune_{t}_f{k}.json'))
            if ch.get('stop'):
                for m in ms:
                    STOPPED.setdefault(m, []).append(f'split {k + 1}: {ch["decision"]}')
    for label, (exp, pre), cpre in MODELS:
        if label in STOPPED:
            NOTE.append(f'{label}: 멈춤 조건(튜닝 COMPLETE < 100) -> 표에서 제외: ' + '; '.join(STOPPED[label])); continue
        gr, mr = C.collect(exp, pre, quiet=True); gc, mc = collect_cls(cpre)
        if mr:
            NOTE.append(f'{label}: 회귀 결과 없음 {mr}'); continue
        if mc:
            NOTE.append(f'{label}: classification runs missing {mc}')
        if not gc:
            continue
        for key in gc:   # same test structures
            if key in gr and set(gc[key].mof_id) != set(gr[key].mof_id):
                NOTE.append(f'{label} {key}: test sets differ (cls {len(gc[key])}, reg {len(gr[key])})')
        folds = C.complete_folds(gc)
        rc, rr = run_rows(label, 'cls', gc), run_rows(label, 'reg', gr); PR += rc + rr
        SC = pd.DataFrame(rc).groupby('split')[MET + ['n_structures', 'n_materials']].mean().loc[folds]
        SR = pd.DataFrame(rr).groupby('split')[MET + ['n_structures', 'n_materials']].mean().loc[folds]
        for k in folds:
            PS.append(dict(model=label, split=k + 1, n_structures=SR.n_structures[k], n_materials=SR.n_materials[k],
                           **{f'cls_{c}': SC[c][k] for c in MET}, **{f'reg_{c}': SR[c][k] for c in MET}))
        ci = boot(C.mat_scores(gr, folds), C.mat_scores(gc, folds), THR['reg'], THR['cls'])
        for c in MET:
            t = C.nb(SR[c], SC[c], 'reg', 'cls'); ms = lambda S: f'{S[c].mean():.3f} ({S[c].std(ddof=1):.3f})'
            row = dict(model=label, metric=NAME[c], Classification=ms(SC), Regression=ms(SR), Difference=round(t['mean_diff'], 4),
                       splits_reg_higher=t['n_A_better'], p=round(t['nb_p'], 4), ci95=f'{ci[c][0]:+.3f} to {ci[c][1]:+.3f}',
                       ci95_lo=ci[c][0], ci95_hi=ci[c][1], nb_ci95=f'{t["ci95_lo"]:+.3f} to {t["ci95_hi"]:+.3f}', n_splits=len(folds),
                       n_test_structures=int(SR.n_structures.sum()), n_test_materials=int(SR.n_materials.sum()))
            (T if c == 'auc' else O).append(row)
        print(T[-1])
    pd.DataFrame(PR).to_csv(H / 'per_run.csv', index=False); pd.DataFrame(PS).to_csv(H / 'per_split.csv', index=False)
    TT = pd.DataFrame(T).drop(columns='metric'); TT.to_csv(H / 'tableS7_new.csv', index=False)
    pd.DataFrame(O).to_csv(H / 'other_metrics.csv', index=False)
    # previous Table S7 (R59-5b: classification trained on 2,611, evaluated on the common 2,609) vs new
    rows = []
    for _, r in TT.iterrows():
        if r.model not in old.index:
            continue
        o = old.loc[r.model]; sig_o, sig_n = o.nb_p < 0.05, r.p < 0.05
        lo_o = float(o.boot_ci95.split(' to ')[0]); hi_o = float(o.boot_ci95.split(' to ')[1])
        ci_o, ci_n = lo_o > 0 or hi_o < 0, r.ci95_lo > 0 or r.ci95_hi < 0
        rows.append(dict(model=r.model, old_cls=o['cls_auc (2,609)'], new_cls=r.Classification, old_reg=o['reg_auc (2,609)'],
                         new_reg=r.Regression, old_diff=o.diff_reg_minus_cls, new_diff=r.Difference, old_splits=o.splits_reg_higher,
                         new_splits=r.splits_reg_higher, old_p=o.nb_p, new_p=r.p, old_ci=o.boot_ci95, new_ci=r.ci95,
                         changed_direction=(o.diff_reg_minus_cls > 0) != (r.Difference > 0), changed_nb_sig=sig_o != sig_n,
                         changed_ci_excludes0=ci_o != ci_n))
    pd.DataFrame(rows).to_csv(H / 'old_vs_new_tableS7.csv', index=False)
    (H / 'analysis_notes.txt').write_text('\n'.join(NOTE) + '\n'); print('\n'.join(NOTE))
