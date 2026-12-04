#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/aggregate_ungrouped.py. Changes only:
  * models: CMoNet (Mean) (runs/ungrouped/ungrouped_best_none_f<k>_s<seed>) and, instruction 25, CGCNN / MOFormer /
    PMTransformer (runs/ungrouped_bench/<model>/<model>_f<k>_s<seed>)
  * score = log10_KH_pred, hydrophilic if >= -3; missing runs are skipped with a note (the v3 script exited 1)
  * --group_file default: groups_2676 (material level); without it the group_id column of test_predictions.csv is used]
Structure level and material level metrics; summary = mean of the fold means; sd_fold = SD (ddof=1) of fold means;
sd_seed = mean within-fold SD. 'common' = per fold, the structures all models predicted (one model -> = full).
  aggregate_ungrouped_B.py --tag <label> --out <dir> [--group_file split_assignment.csv]"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import RUNS, THR, done, read_pred   # noqa: E402

MODELS = {'MEFNet (GCCA)': ('ungrouped', 'ungrouped_best_gcca'), 'MEFNet (Mean)': ('ungrouped', 'ungrouped_best_none'), 'CGCNN': ('ungrouped_bench/cgcnn', 'cgcnn'),
          'MOFormer': ('ungrouped_bench/moformer', 'moformer'), 'PMTransformer': ('ungrouped_bench/pmt', 'pmt')}   # instruction 25
NOT_AVAILABLE = []
COLS = ['accuracy', 'f1_weighted', 'roc_auc', 'hydrophilic_recall', 'hydrophilic_f1', 'mcc']
FOLDS, SEEDS = range(5), [22, 32, 42]


def metrics(y, p):
    yh = (p >= THR).astype(int)
    return dict(accuracy=accuracy_score(y, yh), f1_weighted=f1_score(y, yh, average='weighted'),
                roc_auc=roc_auc_score(y, p), hydrophilic_recall=recall_score(y, yh, zero_division=0),
                hydrophilic_f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh))


def both(df):
    out = {}
    s = metrics(df['y_true'].to_numpy(), df['score'].to_numpy())
    g = df.groupby(['group_id', 'y_true'], as_index=False)['score'].mean()
    m = metrics(g['y_true'].to_numpy(), g['score'].to_numpy())
    out.update(n_structures=len(df), n_materials=len(g))
    out.update({f'{k}_structure': v for k, v in s.items()})
    out.update({f'{k}_material': v for k, v in m.items()})
    return out


def summarize(runs):
    rows = []
    cols = [f'{c}_{lv}' for lv in ('structure', 'material') for c in COLS]
    for model, t in runs.groupby('model', sort=False):
        fm = t.groupby('fold')[cols].mean()
        r = dict(model=model, n_runs=len(t), n_folds=len(fm),
                 n_structures_mean=t['n_structures'].mean(), n_materials_mean=t['n_materials'].mean())
        for c in cols:
            r[f'{c}_mean'] = fm[c].mean()
            r[f'{c}_sd_fold'] = fm[c].std(ddof=1)
            r[f'{c}_sd_seed'] = t.groupby('fold')[c].std(ddof=1).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--group_file', default=None)
    a = ap.parse_args()
    gmap = None
    if a.group_file:
        g = pd.read_csv(a.group_file, usecols=['coreid', 'group_id'])
        gmap = dict(zip(g['coreid'], g['group_id']))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    preds, missing = {}, []
    for model, (fam, pre) in MODELS.items():
        for k in FOLDS:
            for s in SEEDS:
                d = RUNS / fam / f'{pre}_f{k}_s{s}'
                if not done(d):
                    missing.append(d.name); continue
                x = read_pred(d, check_gid=False)
                if gmap is not None:
                    x['group_id'] = x['mof_id'].map(gmap); assert x.group_id.notna().all(), d
                assert not x['mof_id'].duplicated().any(), d
                preds[model, k, s] = x
    if missing:
        print(f'[skip] {len(missing)} runs not finished:', ' '.join(missing))
    if not preds:
        print('[skip] no finished ungrouped run'); return
    full, common = [], []
    for k in FOLDS:
        ids = None
        for (m, kk, s), d in preds.items():
            if kk == k:
                ids = set(d['mof_id']) if ids is None else ids & set(d['mof_id'])
        for (m, kk, s), d in preds.items():
            if kk != k:
                continue
            base = dict(set=a.tag, model=m, fold=k, seed=s)
            full.append({**base, **both(d)})
            common.append({**base, **both(d[d['mof_id'].isin(ids)])})
    for name, rows in (('full', full), ('common', common)):
        r = pd.DataFrame(rows)
        r.to_csv(out / f'{a.tag}_{name}_runs.csv', index=False, float_format='%.6f')
        sm = summarize(r)
        sm.insert(0, 'set', a.tag)
        sm.to_csv(out / f'{a.tag}_{name}_summary.csv', index=False, float_format='%.4f')
        print(f'== {a.tag} {name}')
        show = ['model', 'n_runs', 'n_structures_mean', 'n_materials_mean'] + [
            f'{c}_{lv}_mean' for lv in ('structure', 'material') for c in ('roc_auc', 'accuracy')]
        print(sm[show].to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
