#!/usr/bin/env python3
"""Main text, Section 3.1: number of trainable parameters of PMTransformer (manuscript: 86.1 million) and MOFormer (11.7 million).
PMTransformer: counted from the stored fine-tuned checkpoints results/runs/regression/pmt/pmt_f{k}_s{seed}/best_weights.ckpt
(assets bundle weights_benchmarks; all parameters of the fine-tuned model are trainable). MOFormer: the value of
analysis/model_size/param_counts.csv. Output: pmt_parameter_count.csv."""
import os
from pathlib import Path
import pandas as pd, torch
ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents if (p / '.cmonet_root').exists()))
rows = []
for f in sorted((ROOT / 'results/runs/regression/pmt').glob('pmt_f*_s*/best_weights.ckpt')):
    sd = torch.load(f, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd)
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point() and 'running_' not in k)
    rows.append(dict(run=f.parent.name, n_parameters=n, n_parameters_million=round(n / 1e6, 2)))
P = pd.DataFrame(rows); P.to_csv(Path(__file__).resolve().parent / 'pmt_parameter_count.csv', index=False)
print(P.to_string(index=False))
pc = pd.read_csv(ROOT / 'analysis/model_size/param_counts.csv'); print(pc[pc.astype(str).apply(lambda r: r.str.contains('MOFormer|PMT', case=False)).any(axis=1)].to_string(index=False))
