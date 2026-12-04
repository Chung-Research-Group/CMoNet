#!/usr/bin/env python3
"""Instruction 35 follow-up: params file of one re-trained final run from followup/tuning/choice/<STUDY>.json
(same content rules as instr35/code/make_params.py). Exit 3 = stop rule (choice 'stop'); exit 10 = nothing to re-train
(study not re-tuned and R28 not adopted -> the instr35 runs stay).
  make_params_fu.py cmonet CHOICE_JSON FOLD OUT_JSON   |  make_params_fu.py cgcnn CHOICE_JSON OUT_JSON"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup'); H = F.parent
kind, ch = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
if ch.get('stop'):
    print(f'[STOP] {ch["study"]}: {ch["decision"]}'); sys.exit(3)
if not ch['adopted'] and ch['study'] not in ('tune_C_cgcnn_f2', 'tune_C_cgcnn_f4'):
    print(f'[NO RETRAIN] {ch["study"]}: {ch["decision"]}'); sys.exit(10)
b = ch['chosen']
if kind == 'cmonet':
    k, out = int(sys.argv[3]), Path(sys.argv[4])
    cc = json.loads((H / 'data/class_counts.json').read_text())[str(k)]
    assert b['data']['n_strong'] == cc['n_strong'] and b['data']['n_weak'] == cc['n_weak']
    d = {'fixed_params': {'n_strong': cc['n_strong'], 'n_weak': cc['n_weak']},
         'best_params': {**b['best_params'], **b['fixed_params']}, 'source': ch.get('r28', {}).get('dir') if ch['adopted'] else ch['base_dir'],
         'decision': ch['decision'], 'split_file': b['data']['split_file'], 'best_val_auc': b['best_val_auc'],
         'best_grad_accum': b.get('best_grad_accum', 1)}
else:
    out = Path(sys.argv[3])
    d = {'best_params': b['best_params'], 'source': ch['r28']['dir'] if ch['adopted'] else ch['base_dir'],
         'decision': ch['decision'], 'best_val_auc': b['best_val_auc'], 'best_grad_accum': b.get('best_grad_accum', 1)}
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    assert json.loads(out.read_text()) == d, f'{out} exists with other content'
else:
    out.write_text(json.dumps(d, indent=2))
print('params', out)
