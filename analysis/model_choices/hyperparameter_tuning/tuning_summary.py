#!/usr/bin/env python3
"""Summary of the hyperparameter searches of CMoNet and CGCNN (Section 2.4; Tables S5, S7, S10, S11, S15).

Per study (tuning/regression_studies/<study>/, from the GitHub release: bash download_data.sh --only tuning):
completed trials, trials that ran out of GPU memory (failed), completed trials with gradient accumulation, best
validation ROC-AUC; the continuous hyperparameter whose best value lies within 5% of the end of its range on the
logarithmic scale (lr 3e-5 to 1e-3, weight decay 1e-4 to 1; the same for CMoNet and CGCNN) and the best validation
ROC-AUC of the search with that range extended tenfold (range_ext_fill/study.db); the selected value and its source
(configs/regression/params_tuned/ and configs/regression/gcca_main/params_tuned/ for T8).
The study databases are read from temporary copies.
Outputs (analysis/model_choices/hyperparameter_tuning/): tuning_summary.csv, micro_batch_counts.csv
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ROOT, out_dir  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
O = out_dir('model_choices/hyperparameter_tuning')
ST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'tuning/regression_studies'
RANGES = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
PARAMS = [ROOT / 'configs/regression/params_tuned', ROOT / 'configs/regression/gcca_main/params_tuned']


def trials(db):
    """Trials of a study database (read from a temporary copy)."""
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / 'study.db'
        shutil.copy(db, cp)
        return optuna.load_study(study_name=None, storage=f'sqlite:///{cp}').trials


def at_bound(params):
    """'name:low' / 'name:high' for each continuous hyperparameter within 5% of an end of its range (log scale)."""
    out = []
    for k, (lo, hi) in RANGES.items():
        x = (np.log(params[k]) - np.log(lo)) / (np.log(hi) - np.log(lo))
        if x < 0.05:
            out.append(f'{k}:low')
        elif x > 0.95:
            out.append(f'{k}:high')
    return out


def micro(ts):
    """Completed trials by micro-batch size (grad_accum 2/4/8 of a batch-256 trial = micro batch 128/64/32)."""
    out = {'COMPLETE no accumulation': 0, 'COMPLETE accum micro 128': 0, 'COMPLETE accum micro 64': 0,
           'COMPLETE accum micro 32': 0, 'COMPLETE accum other': 0}
    for t in ts:
        if t.state.name != 'COMPLETE':
            continue
        acc = int(t.user_attrs.get('grad_accum', 1) or 1)
        if acc <= 1:
            out['COMPLETE no accumulation'] += 1
            continue
        mb = t.user_attrs.get('micro_batch') or int(t.params.get('batch_size', 0)) // acc
        k = f'COMPLETE accum micro {mb}'
        out[k if k in out else 'COMPLETE accum other'] += 1
    return out


rows, mc = [], []
for d in sorted(p for p in ST.iterdir() if p.is_dir() and p.name.startswith('tune_')):
    ts = trials(d / 'study.db')
    done = [t for t in ts if t.state.name == 'COMPLETE']
    flags = at_bound(max(done, key=lambda t: t.value).params)
    ext = trials(d / 'range_ext_fill/study.db') if (d / 'range_ext_fill/study.db').exists() else None
    pf = next(p / f'{d.name}.json' for p in PARAMS if (p / f'{d.name}.json').exists())
    sel = json.loads(pf.read_text())
    rows.append(dict(study=d.name, completed_trials=len(done), failed_trials_out_of_memory=sum(t.state.name == 'FAIL' for t in ts),
                     completed_with_gradient_accumulation=sum(int(t.user_attrs.get('grad_accum', 1) or 1) > 1 for t in done),
                     best_val_auc=max(t.value for t in done), best_at_search_bound=','.join(flags) or 'none',
                     extended_search_best_val_auc=max(t.value for t in ext if t.state.name == 'COMPLETE') if ext else None,
                     selected_val_auc=sel['best_val_auc'],
                     selected_from='extended search (higher)' if 'widened' in sel.get('decision', '') else 'study',
                     grad_accum=sel.get('grad_accum'), source=sel['source']))
    mc.append(dict(study=d.name, db='study', **micro(ts)))
    if ext:
        mc.append(dict(study=d.name, db='extended search', **micro(ext)))
pd.DataFrame(rows).to_csv(O / 'tuning_summary.csv', index=False)
pd.DataFrame(mc).to_csv(O / 'micro_batch_counts.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
