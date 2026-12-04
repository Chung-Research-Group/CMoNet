#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/aggregate_cv.py (package aggregate_cv.py). Changes only:
  * runs: stageB/runs/{group,cgcnn,moformer,pmt} (MOFormer prefix 'moformer'); splits split_v2keep_cn/cv5_folds; test sets
    of MOFormer = stageB/data/moformer/fold<k>/id_map.csv split 'test', of PMT = stageB/data/pmt_src/fold<k>/test_hydrophobicity.json
  * score = log10_KH_pred, hydrophilic if >= -3 (instead of y_pred_proba >= 0.5); results.json check against the
    regression keys (auc_material, accuracy_material, f1_weighted_material, recall_hydrophilic_material, n_materials);
    hydrophilic_f1 is not stored in the regression results.json and is not checked
  * missing runs are listed as 'missing files' (as before) and never abort; --allow_partial is the default here
    (exit code 1 only for problems other than missing runs)]
Material-level: scores averaged over (group_id, y_true).
Writes to --out: cv_full_runs.csv / cv_full_summary.csv, cv_common_runs.csv / cv_common_summary.csv, cv_common_paired.csv
Summary: mean over the fold means; sd_fold = SD (ddof=1) of the fold means; sd_seed = mean within-fold SD over seeds."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse, csv, json, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as _O, RUNS, CVD, B as SB, GID, THR, done, read_pred   # noqa: E402

MODELS = {'MEFNet (GCCA)': ('group', 'best_gcca'), 'MEFNet (Mean)': ('group', 'best_none'), 'MEFNet (Gate)': ('group', 'best_gate'),
          'abl_novol_gcca': ('group', 'abl_novol_gcca'), 'abl_nochg_gcca': ('group', 'abl_nochg_gcca'), 'abl_novol_mean': ('group', 'abl_novol_mean'), 'abl_nochg_mean': ('group', 'abl_nochg_mean'), 'abl_nogrid': ('group', 'abl_nogrid'),
          'abl_graphonly': ('group', 'abl_graphonly'), 'abl_nograph': ('group', 'abl_nograph'), 'abl_gridonly': ('group', 'abl_gridonly'),
          'abl_graphonly_nochg': ('group', 'abl_graphonly_nochg'), 'CGCNN': ('cgcnn', 'cgcnn'),
          'MOFormer': ('moformer', 'moformer'), 'PMTransformer': ('pmt', 'pmt')}
COLS = ['accuracy', 'f1_weighted', 'roc_auc', 'hydrophilic_recall', 'hydrophilic_f1', 'mcc']
FOLDS, SEEDS = range(5), [22, 32, 42]

def material_metrics(df):
    g = df.groupby(['group_id', 'y_true'], as_index=False)['score'].mean()
    y, p = g['y_true'].to_numpy(), g['score'].to_numpy(); yh = (p >= THR).astype(int)
    return dict(n_structures=len(df), n_materials=len(g), accuracy=accuracy_score(y, yh), f1_weighted=f1_score(y, yh, average='weighted'),
                roc_auc=roc_auc_score(y, p), hydrophilic_recall=recall_score(y, yh, zero_division=0),
                hydrophilic_f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh))

def summarize(runs):
    rows = []
    for model, t in runs.groupby('model', sort=False):
        fm = t.groupby('fold')[COLS].mean()
        r = dict(model=model, n_runs=len(t), n_folds=len(fm), n_materials_mean=t['n_materials'].mean())
        for c in COLS:
            r[f'{c}_mean'] = fm[c].mean(); r[f'{c}_sd_fold'] = fm[c].std(ddof=1)
            r[f'{c}_sd_seed'] = t.groupby('fold')[c].std(ddof=1).mean()
        rows.append(r)
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=_O / 'main_comparison/analysis/aggregate_cv'); ap.add_argument('--reference', default='MEFNet (GCCA)')
    a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
    exp = {}
    for k in FOLDS:
        t = json.loads((CVD / f'split_fold{k}.json').read_text())['test']
        mo = [r['coreid'] for r in csv.DictReader(open(SB / f'data/moformer/fold{k}/id_map.csv', encoding='utf-8')) if r['split'] == 'test']
        pm = json.loads((SB / f'data/pmt_src/fold{k}/test_hydrophobicity.json').read_text())
        exp[k] = dict(group=set(t), cgcnn=set(t), moformer=set(mo), pmt=set(pm))
    full, preds, bad, missing = [], {}, [], []
    for model, (fam, pre) in MODELS.items():
        for k in FOLDS:
            for s in SEEDS:
                run = f'{pre}_f{k}_s{s}'; d = RUNS / fam / run
                if not done(d):
                    missing.append(run); continue
                df = read_pred(d)
                r = json.loads((d / 'results.json').read_text())
                if set(df['mof_id']) != exp[k][fam] or df['mof_id'].duplicated().any():
                    bad.append((run, f'ids differ from fold test set ({len(df)} rows, expected {len(exp[k][fam])})')); continue
                if r.get('seed', s) != s: bad.append((run, 'seed', r.get('seed')))
                if (df['mof_id'].map(GID) != df['group_id']).any(): bad.append((run, 'group_id'))
                m = material_metrics(df)
                ref = dict(accuracy=r['accuracy_material'], f1_weighted=r['f1_weighted_material'], roc_auc=r['auc_material'],
                           hydrophilic_recall=r['recall_hydrophilic_material'])
                for c, v in ref.items():     # results.json holds 6 dp
                    if abs(m[c] - v) > 2e-3: bad.append((run, c, round(m[c], 4), v))
                if m['n_materials'] != r['n_materials']: bad.append((run, 'n_materials', m['n_materials'], r['n_materials']))
                full.append(dict(model=model, fold=k, seed=s, run=run, **m)); preds[(model, k, s)] = df
    print(f'runs read: {len(full)} / {len(MODELS) * 15}; not finished: {len(missing)}')
    fr = pd.DataFrame(full)
    if not fr.empty:
        fr.to_csv(out / 'cv_full_runs.csv', index=False, float_format='%.6f')
        summarize(fr).to_csv(out / 'cv_full_summary.csv', index=False, float_format='%.4f')
    rows = []
    for k in FOLDS:
        have = [d for key, d in preds.items() if key[1] == k]
        complete = all((m, k, s) in preds for m in MODELS for s in SEEDS)
        if not complete:
            print(f'fold {k}: incomplete, left out of the common set'); continue
        common = set.intersection(*[set(d['mof_id']) for d in have]); print(f'fold {k}: common structures {len(common)}')
        for (m, kk, s), d in preds.items():
            if kk == k:
                rows.append(dict(model=m, fold=k, seed=s, **material_metrics(d[d['mof_id'].isin(common)])))
    if rows:
        cr = pd.DataFrame(rows); cr.to_csv(out / 'cv_common_runs.csv', index=False, float_format='%.6f')
        summarize(cr).to_csv(out / 'cv_common_summary.csv', index=False, float_format='%.4f')
        fm = cr.groupby(['model', 'fold'])[COLS].mean()
        pr = []
        for m in MODELS:
            if m == a.reference: continue
            for c in COLS:
                dif = (fm.loc[a.reference][c] - fm.loc[m][c])
                pr.append(dict(reference=a.reference, model=m, metric=c, mean_diff=dif.mean(), sd_diff=dif.std(ddof=1), n_folds=len(dif),
                               folds_reference_higher=int((dif > 0).sum()), **{f'fold{k}': v for k, v in dif.items()}))
        pd.DataFrame(pr).to_csv(out / 'cv_common_paired.csv', index=False, float_format='%.4f')
    else:
        print('[skip] common set: no fold with all 13 models x 3 seeds finished')
    if missing:
        print('NOT FINISHED (skipped):', ' '.join(missing))
    for b in bad: print('PROBLEM', *b)
    print('problems:', len(bad))
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
