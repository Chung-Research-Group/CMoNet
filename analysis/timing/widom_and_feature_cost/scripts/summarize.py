"""R31: one table of per-structure times for the 30 structures + Widom vs database K_H (reference only).
Inputs (R31_cost/): sample_30.csv, widom_summary.csv, time_pacman_cpu.csv, time_features.csv, time_infer_cpu.csv,
       ../R31_R37_inventory/grid_time_stored_all.csv (gen_seconds stored when the grids were made), fig1_data.csv.
Outputs: time_table_30.csv (per structure), time_table_summary.csv (median, min, max), widom_vs_database.csv/.png."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = legacy('revision/results_revision/R31_cost')
S = pd.read_csv(H / 'sample_30.csv')
W = pd.read_csv(H / 'widom_summary.csv')
P = pd.read_csv(H / 'time_pacman_cpu.csv')[['mof_id', 'pacman_s', 'output_written']]
F = pd.read_csv(H / 'time_features.csv')
I = pd.read_csv(H / 'time_infer_cpu.csv')
G = pd.read_csv(H.parent / 'R31_R37_inventory/grid_time_stored_all.csv')[['mof_id', 'gen_seconds']]
D = pd.read_csv(legacy('MEFNet_package/data/dataset/fig1_data.csv'),
                usecols=['coreid', 'K_H(mmol/g) Pa)']).rename(columns={'coreid': 'mof_id', 'K_H(mmol/g) Pa)': 'K_H_database'})
T = (S[['mof_id', 'n_atoms', 'volume_A3', 'bin']]
     .merge(W, on='mof_id', how='left').merge(P, on='mof_id', how='left')
     .merge(F[['mof_id', 'graph_s', 'grid_s']], on='mof_id', how='left')
     .merge(G.rename(columns={'gen_seconds': 'grid_stored_gen_s'}), on='mof_id', how='left')
     .merge(I[['mof_id', 'load_s', 'forward_s', 'total_s']].rename(columns={'load_s': 'infer_load_s', 'forward_s': 'infer_forward_s',
                                                                        'total_s': 'infer_total_s'}), on='mof_id', how='left')
     .merge(D, on='mof_id', how='left'))
assert len(T) == 30 and T.mof_id.is_unique
# cycles / time to 10%: measured when a run reached it; otherwise extrapolated from the last real run (largest cycles)
# with N = cycles * (rel_err / 0.10)^2 and that run's wall time per cycle
RR = pd.read_csv(H / 'widom_runs.csv'); RR = RR[RR.returncode == 0]
est = []
for m in T.mof_id:
    g = RR[RR.mof_id == m]; ok = g[g.rel_err <= 0.10]
    if len(ok):
        r = ok.iloc[0]; est.append(dict(mof_id=m, widom10_basis='measured', widom10_cycles=int(r.cycles), widom10_wall_s=r.wall_s,
                                        widom_last_cycles=int(g.cycles.max()), widom_last_rel_err=g.loc[g.cycles.idxmax(), 'rel_err']))
    else:
        r = g.loc[g.cycles.idxmax()]; n = r.cycles * (r.rel_err / 0.10) ** 2
        est.append(dict(mof_id=m, widom10_basis='extrapolated', widom10_cycles=int(round(n, -3)), widom10_wall_s=r.wall_s / r.cycles * n,
                        widom_last_cycles=int(r.cycles), widom_last_rel_err=r.rel_err))
T = T.merge(pd.DataFrame(est), on='mof_id').drop(columns=['cycles_for_10pct', 'wall_s_for_10pct'])
T['cmonet_pipeline_s'] = T.pacman_s + T.graph_s + T.grid_s + T.infer_total_s
T['widom10_over_cmonet'] = T.widom10_wall_s / T.cmonet_pipeline_s
T.to_csv(H / 'time_table_30.csv', index=False)
cols = ['wall_s_per_1000_cycles', 'widom10_cycles', 'widom10_wall_s', 'pacman_s', 'grid_s', 'grid_stored_gen_s', 'graph_s',
        'infer_load_s', 'infer_forward_s', 'infer_total_s', 'cmonet_pipeline_s', 'widom10_over_cmonet']
Sm = pd.DataFrame({c: dict(median=T[c].median(), min=T[c].min(), max=T[c].max(), n=T[c].notna().sum()) for c in cols}).T
M = T[T.widom10_basis == 'measured']
for c in ('widom10_cycles', 'widom10_wall_s', 'widom10_over_cmonet'):
    Sm.loc[c + '_measured_only'] = dict(median=M[c].median(), min=M[c].min(), max=M[c].max(), n=len(M))
Sm.to_csv(H / 'time_table_summary.csv'); print(Sm.to_string(float_format=lambda x: f'{x:.4g}'))
print(T[['mof_id', 'n_atoms', 'volume_A3', 'wall_s_per_1000_cycles', 'widom10_basis', 'widom10_cycles', 'widom10_wall_s',
         'widom_last_cycles', 'widom_last_rel_err', 'pacman_s', 'grid_s', 'graph_s', 'infer_total_s']].to_string(
    index=False, float_format=lambda x: f'{x:.4g}'))
print('reached 10%:', int(T.reached_10pct.sum()), '/ 30')
# Widom vs database (reference only, not for the manuscript)
V = T[['mof_id', 'K_H_widom', 'K_H_widom_rel_err', 'reached_10pct', 'K_H_database']].copy()
ok = V.K_H_widom.gt(0) & V.K_H_database.gt(0)
x, y = np.log10(V.K_H_database[ok]), np.log10(V.K_H_widom[ok])
V['log10_ratio_widom_over_db'] = np.log10(V.K_H_widom / V.K_H_database)
V.to_csv(H / 'widom_vs_database.csv', index=False)
print(f'Widom vs database (log10, n={ok.sum()}): Pearson r={pearsonr(x, y)[0]:.3f}  Spearman={spearmanr(x, y)[0]:.3f}  '
      f'median log10 ratio={V.log10_ratio_widom_over_db.median():.2f}  same side of 1e-3: '
      f'{((V.K_H_widom > 1e-3) == (V.K_H_database > 1e-3))[ok].sum()}/{ok.sum()}')
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.scatter(x, y, s=12, color='#2a6f97')
lo, hi = min(x.min(), y.min()) - .3, max(x.max(), y.max()) + .3
ax.plot([lo, hi], [lo, hi], color='#999', lw=.7); ax.axhline(-3, color='#bbb', lw=.5, ls='--'); ax.axvline(-3, color='#bbb', lw=.5, ls='--')
ax.set_xlabel('log$_{10}K_\\mathrm{H}$ database'); ax.set_ylabel('log$_{10}K_\\mathrm{H}$ Widom (this work)')
ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(H / 'widom_vs_database.png', dpi=300)
