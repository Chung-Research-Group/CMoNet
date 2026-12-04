#!/usr/bin/env python3
"""Instruction 35: final CGCNN classification run = MEFNet_package train_cgcnn.py (unchanged) with the study's best params,
300 epochs, patience 30 (as the package nested CGCNN runs).  run_cgcnn_final.py PARAMS_JSON -- <train_cgcnn args>"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, subprocess, sys
i = sys.argv.index('--'); p = json.load(open(sys.argv[1]))['best_params']
hp = [f'--{k} {p[k]}' for k in ('lr', 'weight_decay', 'batch_size', 'atom_fea_len', 'n_conv', 'h_fea_len', 'n_h')]
cmd = [sys.executable, str(legacy('MEFNet_package/code/5_benchmarks/cgcnn/train_cgcnn.py'))] + \
      sys.argv[i + 1:] + ' '.join(hp).split()
print(' '.join(cmd), flush=True); sys.exit(subprocess.call(cmd))
