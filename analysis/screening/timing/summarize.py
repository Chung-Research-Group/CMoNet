#!/usr/bin/env python3
"""Table S21: time per structure of Widom insertion and of the CMoNet steps, for the 30 structures of raw/sample_30.csv.

Inputs: widom_runs.csv (run_widom.py) and raw/time_{pacman,graph,grid,inference}.csv (time_steps.py).
Widom time to a relative error of 10%: the first run that reached it ('measured'); otherwise extrapolated from the run
with the most cycles, N = cycles * (rel_err / 0.10)^2 at its time per cycle ('extrapolated').
Outputs: time_per_structure.csv (seconds), time_summary.csv (median, minimum, maximum of each step)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import out_dir  # noqa: E402

H = Path(__file__).resolve().parent
O = out_dir('screening/timing')
S = pd.read_csv(H / 'raw/sample_30.csv')
RR = pd.read_csv(H / 'widom_runs.csv')
RR = RR[RR.returncode == 0]
rows = []
for m in S.mof_id:
    g = RR[RR.mof_id == m]
    c1 = g[g.stage == 'c1000'].iloc[0]
    ok = g[g.rel_err <= 0.10]
    if len(ok):
        r = ok.iloc[0]
        rows.append(dict(mof_id=m, widom_s_per_1000_cycles=c1.wall_s, widom_cycles_to_10pct=int(r.cycles),
                         widom_s_to_10pct=r.wall_s, widom_to_10pct_basis='measured'))
    else:
        r = g.loc[g.cycles.idxmax()]
        n = r.cycles * (r.rel_err / 0.10) ** 2
        rows.append(dict(mof_id=m, widom_s_per_1000_cycles=c1.wall_s, widom_cycles_to_10pct=int(round(n, -3)),
                         widom_s_to_10pct=r.wall_s / r.cycles * n, widom_to_10pct_basis='extrapolated'))
T = S.merge(pd.DataFrame(rows), on='mof_id')
T = T.merge(pd.read_csv(H / 'raw/time_pacman.csv'), on='mof_id').merge(pd.read_csv(H / 'raw/time_graph.csv'), on='mof_id')
G = pd.read_csv(H / 'raw/time_grid.csv').rename(columns={'n_points': 'grid_points'})[['mof_id', 'grid_points', 'grid_s']]
I = pd.read_csv(H / 'raw/time_inference.csv').rename(columns={'load_s': 'inference_load_s', 'forward_s': 'inference_forward_s',
                                                               'infer_s': 'inference_s'})
T = T.merge(G, on='mof_id').merge(I[['mof_id', 'inference_load_s', 'inference_forward_s', 'inference_s']], on='mof_id')
T['cmonet_sum_s'] = T.pacman_s + T.graph_s + T.grid_s + T.inference_s
assert len(T) == 30
T.to_csv(O / 'time_per_structure.csv', index=False)
STEPS = [('Widom insertion, per 1,000 cycles', 'widom_s_per_1000_cycles'), ('Widom insertion, to 10% relative error', 'widom_s_to_10pct'),
         ('PACMAN charges', 'pacman_s'), ('Electrostatic grid (0.5 A spacing)', 'grid_s'), ('Crystal graph', 'graph_s'),
         ('CMoNet (GCCA) inference', 'inference_s')]
R = [dict(step=n, median_s=T[c].median(), min_s=T[c].min(), max_s=T[c].max(), n=int(T[c].notna().sum())) for n, c in STEPS]
R.append(dict(step='CMoNet, sum of the step medians', median_s=sum(T[c].median() for c in ('pacman_s', 'grid_s', 'graph_s', 'inference_s')),
              min_s=None, max_s=None, n=30))
pd.DataFrame(R).to_csv(O / 'time_summary.csv', index=False)
print(pd.DataFrame(R).to_string(index=False))
