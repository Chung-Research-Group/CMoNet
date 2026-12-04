#!/usr/bin/env python3
"""followup/manifest.tsv: one row per follow-up job (final rc, attempts, times, what happened, OOM handling)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, pandas as pd
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup')
jobs = [l.split('\t')[0] for l in (F / 'jobs.tsv').read_text().splitlines() if l.strip() and not l.startswith('#')]
rm = pd.read_csv(F / 'runner_manifest.tsv', sep='\t', header=None, names=['job', 'gpu', 'start', 'end', 'rc', 'attempt'])
rows = []
for j in jobs:
    r = rm[rm.job == j]; log = (F / f'logs/{j}.log').read_text(errors='ignore') if (F / f'logs/{j}.log').exists() else ''
    row = dict(job=j, final_rc=r.rc.iloc[-1] if len(r) else 'not_run', attempts=len(r), start=r.start.iloc[0] if len(r) else '',
               end=r.end.iloc[-1] if len(r) else '', action='', oom_handling='')
    if j.startswith('fu_tune_'):
        st = j[3:]; bp = json.load(open(F / f'tuning/studies/{st}/best_params.json'))
        row['action'] = f're-tuned from scratch: COMPLETE {bp["n_complete"]}, FAIL {bp.get("n_fail", 0)}, best val AUC {bp["best_val_auc"]:.4f}'
        row['oom_handling'] = f'trials finished with grad accumulation: {bp.get("n_grad_accum", 0)}'
    elif j.startswith('r28_'):
        st = j[4:]; c = json.load(open(F / f'tuning/choice/{st}.json')); row['action'] = c['decision']
        if c.get('r28'):
            x = c['r28']; row['action'] += f' (base {c["base_best_val_auc"]:.4f} -> R28 {x["best_val_auc"]:.4f}, COMPLETE {x["n_complete"]})'
            row['oom_handling'] = f'FAIL {x["n_fail"]}; trials with grad accumulation {x["n_grad_accum"]}'
    else:
        row['action'] = 'NO_RETRAIN (study not changed)' if 'NO_RETRAIN' in log else 'retrained'
        o = F / f'oom_log/{j}.json'
        if o.exists() and row['action'] == 'retrained':
            row['oom_handling'] = ' -> '.join(f"bs{a['batch_size']}x{a.get('grad_accum', 256 // a['batch_size'] if 'x' in Path(a.get('params', '')).stem.split('_bs')[-1] else 1)}{'(OOM)' if a['oom'] else '(ok)'}" for a in json.load(open(o)))
    rows.append(row)
pd.DataFrame(rows).to_csv(F / 'manifest.tsv', sep='\t', index=False); print(len(rows), 'rows')
