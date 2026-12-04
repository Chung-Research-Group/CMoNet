"""instr35/manifest.tsv: one row per job (final rc, attempts, OOM handling), from runner_manifest.tsv + oom_log + study logs."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, pandas as pd
from pathlib import Path
H = legacy('revision/stageB_final_gcca/instr35')
jobs = [l.split('\t')[0] for l in (H / 'jobs.tsv').read_text().splitlines() if l.strip() and not l.startswith('#')]
rm = pd.read_csv(H / 'runner_manifest.tsv', sep='\t', header=None, names=['job', 'gpu', 'start', 'end', 'rc', 'attempt'])
rows = []
for j in jobs:
    r = rm[rm.job == j]
    row = dict(job=j, final_rc=int(r.rc.iloc[-1]) if len(r) else 'not_run', attempts=len(r),
               start=r.start.iloc[0] if len(r) else '', end=r.end.iloc[-1] if len(r) else '', oom_handling='', note='')
    if j.startswith('tune_'):
        bp = json.load(open(H / f'tuning/studies/{j}/best_params.json'))
        row['oom_handling'] = f"COMPLETE {bp['n_complete']}; FAIL(OOM) {bp.get('n_fail', 0)}; trials finished with grad accumulation {bp.get('n_grad_accum', 0)}"
        e = H / f'tuning/studies/{j}/error_trials.json'
        if e.exists():
            row['note'] = f'non-OOM error trials (value 0.0): {len(json.load(open(e)))}'
        if bp['n_complete'] < 100:
            row['note'] = 'STOP: COMPLETE < 100 -> final runs of this model not used'
    else:
        o = H / f'oom_log/{j}.json'
        if o.exists():
            L = json.load(open(o))
            row['oom_handling'] = ' -> '.join(f"bs{a['batch_size']}{'(OOM)' if a['oom'] else '(ok)'}" for a in L)
    if j.startswith('cgcnn_') and row['final_rc'] == 3:
        row['note'] = 'exit 3 from make_params.py: study COMPLETE < 100 (stop rule); retried once by runner, same result'
    elif j.startswith('cgcnn_'):
        row['note'] = 'finished, but CGCNN excluded from Table S7 (stop rule in splits 3, 5)'
    if j.startswith('pmt_'):
        row['note'] = (row['note'] + '; ' if row['note'] else '') + '*.ckpt deleted after prediction (R05 procedure)'
    rows.append(row)
M = pd.DataFrame(rows); M.to_csv(H / 'manifest.tsv', sep='\t', index=False)
print(len(M), 'jobs;', M.final_rc.value_counts().to_dict()); print(M[M.final_rc != 0].to_string(index=False))
