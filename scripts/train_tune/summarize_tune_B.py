#!/usr/bin/env python3
"""Instruction 24 step 1: per-study trial/FAIL counts, best val AUC, R28 boundary flag (lr, weight_decay best in the
outer 5 % of the log10 search range), OOM params list. Output: stageB/tune_summary/tune_summary.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, math
from pathlib import Path
import pandas as pd, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
S = legacy('revision/stageB'); ST = S / 'studies'
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
def edge(v, lo, hi):
    f = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return 'low' if f <= 0.05 else ('high' if f >= 0.95 else ''), round(f, 3)
rows = []
for d in sorted(p for p in ST.iterdir() if p.is_dir()):
    st = optuna.load_study(study_name=None, storage=f'sqlite:///{d}/study.db')
    t = pd.DataFrame(dict(state=[x.state.name for x in st.trials])); b = json.loads((d / 'best_params.json').read_text())
    oom = json.loads((d / 'oom_trials.json').read_text()) if (d / 'oom_trials.json').exists() else []
    r = dict(study=d.name, n_trials=len(t), complete=int((t.state == 'COMPLETE').sum()), fail=int((t.state == 'FAIL').sum()),
             other=int((~t.state.isin(['COMPLETE', 'FAIL'])).sum()), oom_logged=len(oom), best_val_auc=round(b['best_val_auc'], 4),
             best_trial=b['best_trial'])
    flags = []
    for k, (lo, hi) in RNG.items():
        e, f = edge(b['best_params'][k], lo, hi); r[k] = b['best_params'][k]; r[k + '_pos'] = f
        if e: flags.append(f'{k}:{e}')
    r['boundary'] = ';'.join(flags); rows.append(r)
D = pd.DataFrame(rows); D.to_csv(S / 'tune_summary/tune_summary.csv', index=False); print(D.to_string(index=False))
