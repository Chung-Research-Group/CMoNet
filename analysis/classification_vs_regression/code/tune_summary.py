#!/usr/bin/env python3
"""Instruction 35: tuning/tune_summary.csv (one row per study: trials by state, OOM-FAIL / accumulation / non-OOM error
counts, best val material ROC-AUC, best params, boundary flag = stage B rule (summarize_tune_B.py): lr / weight_decay best in
the outer 5 % of the log10 search range; categorical best at the smallest / largest choice listed separately) and
tuning/study_to_model.csv (which final model used which study)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, math
from pathlib import Path
import pandas as pd, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
H = legacy('revision/stageB_final_gcca/instr35'); ST = H / 'tuning/studies'
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
CAT = {'batch_size': [32, 64, 128, 256], 'atom_fea_len': [64, 128, 256], 'n_conv': [3, 4, 5], 'graph_hidden_dim': [128, 256, 512],
       'grid_hidden_dim': [128, 256, 512], 'h_fea_len': [128, 256, 512], 'n_h': [1, 2, 3], 'embed_dim': [128, 256],
       'fusion_hidden_dim': [128, 256], 'dropout': [0.1, 0.15, 0.2, 0.3], 'n_attn_heads': [2, 4, 8]}


def edge(v, lo, hi):
    f = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return 'low' if f <= 0.05 else ('high' if f >= 0.95 else ''), round(f, 3)


rows = []
for d in sorted(p for p in ST.iterdir() if p.is_dir()):
    r = dict(study=d.name)
    db = d / 'study.db'
    if db.exists():
        st = optuna.load_study(study_name=None, storage=f'sqlite:///{db}')
        s = pd.Series([t.state.name for t in st.trials])
        r.update(n_trials=len(s), complete=int((s == 'COMPLETE').sum()), fail=int((s == 'FAIL').sum()),
                 other=int((~s.isin(['COMPLETE', 'FAIL'])).sum()),
                 complete_with_accum=sum(t.state.name == 'COMPLETE' and t.user_attrs.get('grad_accum', 1) > 1 for t in st.trials))
    for f, k in (('oom_trials.json', 'oom_fail_logged'), ('accum_trials.json', 'accum_retries_logged'), ('error_trials.json', 'non_oom_error_trials')):
        r[k] = len(json.loads((d / f).read_text())) if (d / f).exists() else 0
    bp = d / 'best_params.json'
    if bp.exists():
        b = json.loads(bp.read_text()); r.update(best_val_auc=round(b['best_val_auc'], 4), best_trial=b['best_trial'],
                                                  best_grad_accum=b.get('best_grad_accum', 1), finished=True)
        flags, cat = [], []
        for k, (lo, hi) in RNG.items():
            e, f = edge(b['best_params'][k], lo, hi); r[k] = b['best_params'][k]; r[k + '_pos'] = f
            if e:
                flags.append(f'{k}:{e}')
        for k, v in b['best_params'].items():
            if k in CAT and v in (CAT[k][0], CAT[k][-1]):
                cat.append(f'{k}={v}')
            if k not in RNG:
                r[k] = v
        r['boundary_lr_wd'] = ';'.join(flags); r['categorical_at_end'] = ';'.join(cat)
    else:
        r['finished'] = False
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(H / 'tuning/tune_summary.csv', index=False); print(D.to_string(index=False))
M = {'CMoNet (GCCA)': 'T2_gcca', 'CMoNet (Mean)': 'T1_none', 'CMoNet (Gate)': 'T3_gate', 'w/o volume (Mean)': 'T1_none',
     'w/o charge (Mean)': 'T6_nochg_mean', 'w/o grid': 'T4_nogrid', 'Graph only': 'T4_nogrid', 'Graph only w/o charge': 'T7_graphonly_nochg',
     'w/o graph': 'T5_nograph', 'Grid only': 'T5_nograph', 'CGCNN': 'C_cgcnn', 'PMTransformer': '(none; paper settings)',
     'MOFormer': '(none; stored classification settings)'}
pd.DataFrame([dict(model=m, study=s if s.startswith('(') else f'tune_{s}_f0..f4') for m, s in M.items()]).to_csv(H / 'tuning/study_to_model.csv', index=False)
