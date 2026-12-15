#!/usr/bin/env python3
"""Section 3.1: number of parameters of the fine-tuned PMTransformer models, counted from their weights
results/runs/regression/pmt/pmt_f{k}_s{seed}/best_weights.ckpt (from the GitHub release, download_data.sh).
Output: analysis/main_results/model_size/pmt_parameter_count.csv
"""
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import RUNS, out_dir  # noqa: E402

rows = []
for f in sorted((RUNS / 'pmt').glob('pmt_f*_s*/best_weights.ckpt')):
    sd = torch.load(f, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd)
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point() and 'running_' not in k)
    rows.append(dict(run=f.parent.name, n_parameters=n, n_parameters_million=round(n / 1e6, 2)))
if not rows:
    sys.exit('no PMTransformer weights found: run bash download_data.sh --only weights')
P = pd.DataFrame(rows)
P.to_csv(out_dir('main_results/model_size') / 'pmt_parameter_count.csv', index=False)
print(P.to_string(index=False))
