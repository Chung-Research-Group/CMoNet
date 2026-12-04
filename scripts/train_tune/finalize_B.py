#!/usr/bin/env python3
"""Instruction 24 step 1: final params per tuning study -> stageB/params_final/<study>.json.
  init            : studies with no FAIL (OOM) trial and no R28 boundary flag -> the stored best, unchanged.
  study <name>    : after the supplement-2 re-run (studies/<name>/rerun_oom/result.json) and, if flagged, the R28 study
                    (studies/<name>/r28/best_params.json): the highest val AUC of {stored best, re-run best, R28 best}
                    (re-run / R28 adopted only if strictly higher)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import pandas as pd
B = legacy('revision/stageB'); ST, PF = B / 'studies', B / 'params_final'
S = pd.read_csv(B / 'tune_summary/tune_summary.csv').set_index('study')
FIX = {'charge_embed_dim': 16}


def write(name, bp, auc, src, note):
    fixed = {} if name.startswith('tuneB_C_') else FIX
    (PF / f'{name}.json').write_text(json.dumps({'best_params': {**bp, **fixed}, 'best_val_auc': auc, 'source': src,
                                                 'decision': note}, indent=2))


def orig(name):
    b = json.loads((ST / name / 'best_params.json').read_text()); assert b['n_trials'] == 100
    return b['best_params'], b['best_val_auc'], str(ST / name / 'best_params.json')


if sys.argv[1] == 'init':
    for name, r in S.iterrows():
        if r.fail == 0 and not isinstance(r.boundary, str) and not (PF / f'{name}.json').exists():
            bp, a, src = orig(name); write(name, bp, a, src, 'stored best (no OOM FAIL, no R28 boundary flag)'); print(name)
elif sys.argv[1] == 'study':
    name = sys.argv[2]; bp, a, src = orig(name); note = 'stored best'
    for sub, lab in (('rerun_oom/result.json', 'supplement-2 OOM re-run'), ('r28/best_params.json', 'R28 widened range')):
        f = ST / name / sub
        if f.exists():
            d = json.loads(f.read_text())
            if d.get('best_val_auc') is not None and d['best_val_auc'] > a:
                bp, a, src, note = d['best_params'], d['best_val_auc'], str(f), f'{lab} (higher than the stored best)'
    write(name, bp, a, src, note); print(name, note, round(a, 4))
