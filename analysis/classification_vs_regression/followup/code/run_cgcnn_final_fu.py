#!/usr/bin/env python3
"""Instruction 35 follow-up: final CGCNN run with followup/code/train_cgcnn_cls.py (package train_cgcnn.py + --grad_accum;
K = 1 is the package loop) and the chosen params, 300 epochs / patience 30. CUDA OOM -> the same run again as
batch/2 x 2, then batch/4 x 4 accumulation (effective batch kept); every attempt logged to LOG_JSON.
  run_cgcnn_final_fu.py PARAMS_JSON LOG_JSON -- <train_cgcnn args (no hyperparameters)>"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, subprocess, sys, time
from pathlib import Path
OOM = ('torch.OutOfMemoryError', 'CUDA out of memory', 'CUDA error: out of memory')
i = sys.argv.index('--'); p = json.load(open(sys.argv[1]))['best_params']; log_json = Path(sys.argv[2])
log_json.parent.mkdir(parents=True, exist_ok=True)
T = str(legacy('revision/stageB_final_gcca/instr35/followup/code') / 'train_cgcnn_cls.py')
bs0 = int(p['batch_size']); L = []; rc = 1
for k in (1, 2, 4):
    if bs0 % k:
        break
    hp = {**{q: p[q] for q in ('lr', 'weight_decay', 'atom_fea_len', 'n_conv', 'h_fea_len', 'n_h')}, 'batch_size': bs0 // k, 'grad_accum': k}
    cmd = [sys.executable, T] + sys.argv[i + 1:] + [x for q, v in hp.items() for x in (f'--{q}', str(v))]
    print(' '.join(cmd), flush=True); t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True); sys.stdout.write(r.stdout); sys.stdout.write(r.stderr); sys.stdout.flush()
    oom = r.returncode != 0 and any(s in r.stdout + r.stderr for s in OOM); rc = r.returncode
    L.append(dict(attempt=len(L) + 1, batch_size=bs0 // k, grad_accum=k, rc=rc, oom=oom, seconds=round(time.time() - t0)))
    log_json.write_text(json.dumps(L, indent=1))
    if not oom:
        break
sys.exit(rc)
