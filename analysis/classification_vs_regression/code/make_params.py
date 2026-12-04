#!/usr/bin/env python3
"""Instruction 35: params file of one final run from its study (as revision/code/make_jobs_v3_final.py params()):
{'fixed_params': n_strong/n_weak of the split's train structures, 'best_params': tuned + pinned charge_embed_dim 16}.
Stop rule: the study must have >= 100 COMPLETE trials, otherwise exit 3 (the model does not go on).
  make_params.py cmonet STUDY_DIR FOLD OUT_JSON      |  make_params.py cgcnn STUDY_DIR OUT_JSON"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
H = legacy('revision/stageB_final_gcca/instr35')
kind, st = sys.argv[1], Path(sys.argv[2])
b = json.loads((st / 'best_params.json').read_text())
if b.get('n_complete', 0) < 100:
    print(f'[STOP] {st.name}: {b.get("n_complete")} COMPLETE trials < 100'); sys.exit(3)
if kind == 'cmonet':
    k, out = int(sys.argv[3]), Path(sys.argv[4])
    cc = json.loads((H / 'data/class_counts.json').read_text())[str(k)]
    assert b['data']['n_strong'] == cc['n_strong'] and b['data']['n_weak'] == cc['n_weak']
    d = {'fixed_params': {'n_strong': cc['n_strong'], 'n_weak': cc['n_weak']},
         'best_params': {**b['best_params'], **b['fixed_params']}, 'source': str(st / 'best_params.json'),
         'split_file': b['data']['split_file'], 'best_val_auc': b['best_val_auc'], 'best_grad_accum': b.get('best_grad_accum', 1)}
else:
    out = Path(sys.argv[3])
    d = {'best_params': b['best_params'], 'source': str(st / 'best_params.json'), 'best_val_auc': b['best_val_auc']}
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    assert json.loads(out.read_text()) == d, f'{out} exists with other content'
else:
    out.write_text(json.dumps(d, indent=2))
print('params', out)
