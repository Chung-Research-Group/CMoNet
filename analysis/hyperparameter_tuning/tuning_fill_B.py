#!/usr/bin/env python3
"""Instruction 25: tuning fill summary and the "changed models" table (no training, no GPU).
(1) fill table: per study stageB/studies/<study>/fill_summary.json (written by stageB/code/fill_B.py): trials, COMPLETE,
    FAIL and COMPLETE-with-gradient-accumulation before / after the fill, best val AUC before / after, R28 flags and the R28
    study result (COMPLETE, FAIL, best val AUC), final source / decision / best val AUC / grad_accum.
    Studies without fill_summary.json are listed as missing (skipped with a note; in --partial mode this is expected).
(2) changed table: per study, whether params_final2/<study>.json best_params differ from
    params_final_incomplete_tuning_20261127/<study>.json (the rule of make_jobs_B_final2.changed), the runs that depend on
    the study (model -> tuning group as make_jobs_B_final*.py), and per dependent run whether it was retrained: the old run
    folder <run>_incomplete_tuning_20261127 exists (renamed by make_jobs_B_final2.py) and whether the new run has finished.
    The extra ungrouped / time CGCNN benchmark runs (runs/ungrouped_bench, runs/time_bench) are new runs, not retraining.
(3) instruction 26: COMPLETE trials by micro batch per study (study.db and r28_fill/study.db, read with optuna from temporary
    copies; user_attrs grad_accum / micro_batch); BatchNorm note in hyperparameter_tuning.md.
Outputs: $STAGEB_OUT/hyperparameter_tuning/{fill_summary.csv, fill_micro_batch_counts.csv, changed_studies.csv, retrained_runs.csv, hyperparameter_tuning.md}"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import B, RUNS, FOLDS, SEEDS, PARTIAL, done, out_dir   # noqa: E402

O = out_dir('hyperparameter_tuning'); SUF = '_incomplete_tuning_20261127'
PF2, PF0 = B / 'params_final2', B / f'params_final{SUF}'
GROUPS = {'best_none': 'T1_none', 'abl_novol_mean': 'T1_none', 'best_gcca': 'T2_gcca', 'best_gate': 'T3_gate',
          'abl_nogrid': 'T4_nogrid', 'abl_graphonly': 'T4_nogrid', 'abl_nograph': 'T5_nograph', 'abl_gridonly': 'T5_nograph',
          'abl_nochg_mean': 'T6_nochg_mean', 'abl_graphonly_nochg': 'T7_graphonly_nochg'}


def dependents(study):
    """(exp, run) of the stage B runs trained with the params of this study (make_jobs_B_final.py)."""
    g, k = study[len('tuneB_'):].rsplit('_f', 1); k = int(k); out = []
    for s in SEEDS:
        if g == 'C_cgcnn':
            out.append(('cgcnn', f'cgcnn_f{k}_s{s}'))
            continue
        out += [('group', f'{m}_f{k}_s{s}') for m, t in GROUPS.items() if t == g]
        if g == 'T1_none':
            out += [('ungrouped', f'ungrouped_best_none_f{k}_s{s}'), ('R33_withoms', f'best_none_withoms_f{k}_s{s}')]
            out += [('time', f'best_none_time_s{s}')] if k == 0 else []
        if g == 'T4_nogrid':
            out += [('R48', f'graphonly_{v}_f{k}_s{s}') for v in ('elemmean', 'shuffled', 'eqeq')]
            out += [('R33_withoms', f'abl_graphonly_withoms_f{k}_s{s}'), ('clip6_0', f'graphonly_clip_f{k}_s{s}')]
            out += [('time', f'abl_graphonly_time_s{s}')] if k == 0 else []
        if g == 'T7_graphonly_nochg' and k == 0:
            out += [('time', f'abl_graphonly_nochg_time_s{s}')]
    return out


studies = sorted(p.name for p in (B / 'studies').iterdir() if p.is_dir() and p.name.startswith('tuneB_'))
rows, miss = [], []
for st in studies:
    f = B / 'studies' / st / 'fill_summary.json'
    if not f.exists():
        miss.append(st); continue
    j = json.loads(f.read_text()); b, a, r, fi = j.get('before'), j['after'], j.get('r28') or {}, j['final']
    if b is None:   # instruction 28: new study (T8_nochg_gcca, tune_gcca_abl_B.py) - nothing stored before the fill
        b = dict(n_trials=0, complete=0, fail=0, accum_complete=0, best_val_auc=None)
    rows.append(dict(study=st, before_trials=b['n_trials'], before_complete=b['complete'], before_fail=b['fail'],
                     before_accum_complete=b.get('accum_complete'), before_best_val_auc=b['best_val_auc'],
                     after_trials=a['n_trials'], after_complete=a['complete'], after_fail=a['fail'],
                     after_accum_complete=a.get('accum_complete'), after_best_val_auc=a['best_val_auc'],
                     r28_flags=','.join(j.get('r28_flags') or []) or 'none', r28_complete=r.get('complete'), r28_fail=r.get('fail'),
                     r28_best_val_auc=r.get('best_val_auc'), final_best_val_auc=fi['best_val_auc'], final_decision=fi['decision'],
                     final_grad_accum=fi.get('grad_accum'), final_source=fi['source']))
if miss:
    print(f'[skip] {len(miss)} of {len(studies)} studies have no fill_summary.json yet' + (' (partial run)' if PARTIAL else '') + ':', ' '.join(miss))
F = pd.DataFrame(rows)


def micro_counts(db):
    """COMPLETE trials by micro batch, read with optuna from a temporary copy of the study db (the live db is never opened).
    grad_accum 2/4/8 of a batch-256 trial -> micro batch 128/64/32 (user_attrs 'micro_batch' if stored, else batch/accum)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = {'COMPLETE no accumulation': 0, 'COMPLETE accum micro 128': 0, 'COMPLETE accum micro 64': 0, 'COMPLETE accum micro 32': 0,
           'COMPLETE accum other': 0}
    if not db.exists():
        return None
    with tempfile.TemporaryDirectory(dir=O) as td:
        cp = Path(td) / 'study.db'; shutil.copy(db, cp)
        for t in optuna.load_study(study_name=None, storage=f'sqlite:///{cp}').trials:
            if t.state.name != 'COMPLETE':
                continue
            acc = int(t.user_attrs.get('grad_accum', 1) or 1)
            if acc <= 1:
                out['COMPLETE no accumulation'] += 1; continue
            mb = t.user_attrs.get('micro_batch') or int(t.params.get('batch_size', 0)) // acc
            k = f'COMPLETE accum micro {mb}'; out[k if k in out else 'COMPLETE accum other'] += 1
    return out


mc = []
for st in [r['study'] for r in rows]:
    for part, db in (('study', B / 'studies' / st / 'study.db'), ('r28_fill', B / 'studies' / st / 'r28_fill/study.db')):
        c = micro_counts(db)
        if c is not None:
            mc.append(dict(study=st, db=part, **c))
MC = pd.DataFrame(mc); MC.to_csv(O / 'fill_micro_batch_counts.csv', index=False)
if len(MC):
    piv = MC.pivot(index='study', columns='db').fillna(0).astype(int)
    piv.columns = [f'{a} ({b})' for a, b in piv.columns]
    F = F.merge(piv.reset_index(), on='study', how='left')
F.to_csv(O / 'fill_summary.csv', index=False)

ch, rr = [], []
for st in studies:
    n, o = PF2 / f'{st}.json', PF0 / f'{st}.json'
    if st.startswith('tuneB_T8_'):   # instruction 28: new GCCA w/o charge study, params in gcca_main/params_final
        state = 'new study (instruction 28, gcca_main/params_final)' if (B / 'gcca_main/params_final' / f'{st}.json').exists() else 'gcca_main params missing'
    elif not n.exists():
        state = 'params_final2 missing'
    elif not o.exists():
        state = 'no old params'
    else:
        state = 'changed' if json.loads(n.read_text())['best_params'] != json.loads(o.read_text())['best_params'] else 'unchanged'
    dep = dependents(st); nre = 0
    for e, r in dep:
        old = (RUNS / e / f'{r}{SUF}').is_dir()
        nre += old
        rr.append(dict(study=st, params=state, exp=e, run=r, old_run_renamed=old, new_run_finished=done(RUNS / e / r) if old else None,
                       retrained=old))
    ch.append(dict(study=st, params=state, n_dependent_runs=len(dep), n_retrained=nre,
                   n_retrained_finished=sum(x['new_run_finished'] for x in rr if x['study'] == st and x['retrained']),
                   fill_summary='yes' if st not in miss else 'missing'))
C = pd.DataFrame(ch); C.to_csv(O / 'changed_studies.csv', index=False)
R = pd.DataFrame(rr); R.to_csv(O / 'retrained_runs.csv', index=False)
inc = [s for s in studies if (B / 'studies' / s / 'FILL_INCOMPLETE').exists()]
show = ['study', 'before_complete', 'before_fail', 'after_complete', 'after_fail', 'after_accum_complete', 'before_best_val_auc',
        'after_best_val_auc', 'r28_flags', 'r28_best_val_auc', 'final_best_val_auc', 'final_decision']
md = ['# Tuning fill (instruction 25)', '',
      f'{len(F)} of {len(studies)} studies with fill_summary.json' + (f'; missing: {", ".join(miss)}' if miss else '') + '.',
      f'FILL_INCOMPLETE: {", ".join(inc) if inc else "none"}.', '',
      '## Fill per study', '', F[show].round(4).to_markdown(index=False) if len(F) else 'no fill_summary.json yet', '',
      'CMoNet (graph encoder) and CGCNN contain BatchNorm; in accumulated trials (micro batch 128/64/32) BatchNorm statistics are computed per micro batch.', '',
      '## COMPLETE trials by micro batch (filled study and R28 study; grad_accum 2/4/8 -> micro batch 128/64/32)', '',
      MC.to_markdown(index=False) if len(MC) else 'no study with fill_summary.json yet', '',
      '## Changed models (params_final2 vs params_final_incomplete_tuning_20261127) and retrained runs', '',
      C.to_markdown(index=False), '',
      'Retrained = the old run folder was renamed <run>_incomplete_tuning_20261127; per-run list: retrained_runs.csv. '
      'MOFormer / PMTransformer have no tuning study and are not retrained.']
(O / 'hyperparameter_tuning.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
