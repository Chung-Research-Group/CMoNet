#!/usr/bin/env python3
"""Tables 1 and 2 and Tables S10-S13 and S15 of the paper as .csv files, from the analysis outputs and the tuned
hyperparameters.

  python -I make_tables.py <analysis root> <out tables dir>

Sources (nothing is recomputed here):
  Table1, Table2    <analysis>/main_results/main_comparison/tables/table1_2_numeric.csv (mean and SD over the five split averages,
                    each the mean of three seeds; class at log10 K_H >= -3) and, for the three descriptor random
                    forests, <analysis>/main_results/descriptor_rf/per_split.csv
  TableS10, S11, S15  tuned hyperparameters of CMoNet, CGCNN and the separately tuned ablation variants
                    (configs/regression/params_tuned/, configs/regression/gcca_main/params_tuned/);
                    hyperparameter_sources.csv lists the file of every value
  TableS12, S13     <analysis>/main_results/main_comparison/tables/table_s12.csv, table_s13.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

AR, OUT = (Path(a).resolve() for a in sys.argv[1:3])
ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / 'configs/regression'
TAB = AR / 'main_results/main_comparison/tables'
OUT.mkdir(parents=True, exist_ok=True)


def save(name, df):
    """Write one table and report its size."""
    df.to_csv(OUT / f'{name}.csv', index=False)
    print(f'wrote {name}.csv ({len(df)} rows)')


# ---------------------------------------------------------------- Tables 1 and 2
N = pd.read_csv(TAB / 'table1_2_numeric.csv').set_index('model')
rf = pd.read_csv(AR / 'main_results/descriptor_rf/per_split.csv')
for k in ('Descriptor RF', 'RF + PACMAN', 'RF + EQeq'):
    x = rf[rf.model == k]
    assert len(x) == 5, k
    for m in ('auc', 'acc', 'f1w', 'mcc', 'rec1'):
        N.loc[k, f'{m}_mean'] = x[m].mean()
        N.loc[k, f'{m}_std'] = x[m].std(ddof=1)
    N.loc[k, 'n_splits'] = 5
MET = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)')]


def cells(key):
    """Mean (SD) over the five splits of each metric of one model."""
    r = N.loc[key]
    return [f'{r[f"{m}_mean"]:.2f} ({r[f"{m}_std"]:.2f})' for m, _ in MET]


T1 = [('GCCA', 'CMoNet (GCCA)'), ('Mean', 'CMoNet (Mean)'), ('Gate', 'CMoNet (Gate)'), ('PMT', 'PMTransformer'),
      ('CGCNN', 'CGCNN'), ('MOFormer', 'MOFormer'), ('Descriptor RF', 'Descriptor RF'),
      ('RF + PACMAN', 'Descriptor RF + PACMAN statistics'), ('RF + EQeq', 'Descriptor RF + EQeq statistics')]
save('Table1', pd.DataFrame([[lab] + cells(k) for k, lab in T1], columns=['Model'] + [c for _, c in MET]))
T2 = [('GCCA', 'CMoNet (GCCA)', '–'), ('w/o volume', 'w/o volume', 'Volume'), ('w/o charge', 'w/o charge', 'Charge embedding'),
      ('w/o grid', 'w/o grid', 'Grid branch'), ('Graph only', 'Graph only', 'Grid branch, volume'),
      ('Graph only w/o charge', 'Graph only w/o charge', 'Grid branch, volume, charge embedding'),
      ('w/o graph', 'w/o graph', 'Graph branch'), ('Grid only', 'Grid only', 'Graph branch, volume')]
save('Table2', pd.DataFrame([[lab, rem] + cells(k) for k, lab, rem in T2],
                            columns=['Model', 'Removed input'] + [c for _, c in MET]))

# ---------------------------------------------------------------- Tables S12 and S13
s12 = pd.read_csv(TAB / 'table_s12.csv')
s12.columns = ['Comparison', 'ΔROC-AUC (splits A higher, p)', 'ΔAccuracy [95% CI]', 'McNemar p', 'ΔMCC [95% CI]',
               'ΔRecall [95% CI]']
save('TableS12', s12)
save('TableS13', pd.read_csv(TAB / 'table_s13.csv', keep_default_na=False))


# ---------------------------------------------------------------- Tables S10, S11, S15 (hyperparameters)
def params(study):
    """Best hyperparameters of one tuning study and the file they come from."""
    for d in ('params_tuned', 'gcca_main/params_tuned'):
        p = CFG / d / f'{study}.json'
        if p.exists():
            return json.loads(p.read_text())['best_params'], f'configs/regression/{d}/{study}.json'
    return None, None


def sci(x):
    """5.39e-4 style."""
    m, e = f'{x:.2e}'.split('e')
    return f'{m}e{int(e)}'


ROWS = [('lr', 'Learning rate'), ('weight_decay', 'Weight decay'), ('batch_size', 'Batch size'), ('dropout', 'Dropout'),
        ('atom_fea_len', 'Atom feature length'), ('n_conv', 'Number of convolution layers'),
        ('graph_hidden_dim', 'Graph hidden dimension'), ('grid_hidden_dim', 'Grid hidden dimension'),
        ('embed_dim', 'Embedding dimension'), ('fusion_hidden_dim', 'Fusion hidden dimension'),
        ('n_attn_heads', 'Number of attention heads')]
CG = [('lr', 'Learning rate'), ('weight_decay', 'Weight decay'), ('batch_size', 'Batch size'), ('atom_fea_len', 'Atom feature length'),
      ('n_conv', 'Number of convolution layers'), ('h_fea_len', 'Hidden feature length'), ('n_h', 'Number of hidden layers')]
SRCS = []


def block(title, group, rows, only=None):
    """Rows (one per hyperparameter, one column per split) of one model."""
    P = []
    for k in range(5):
        bp, src = params(f'tune_{group}_f{k}')
        P.append(bp)
        SRCS.append(dict(model=title, split=k + 1, study=f'tune_{group}_f{k}', source=src))
    out = []
    for key, lab in rows:
        if all(p is None or key not in p for p in P) or (only and key not in only):
            continue
        c = []
        for p in P:
            v = p.get(key) if p else None
            c.append('n/a' if v is None else sci(v) if key in ('lr', 'weight_decay') else
                     f'{v:.2f}' if key == 'dropout' else str(int(v)))
        out.append([title, lab] + c)
    return out


HC = ['Model', 'Parameter'] + [f'Split {k}' for k in range(1, 6)]
s10 = []
for title, g in (('CMoNet (GCCA)', 'T2_gcca'), ('CMoNet (Mean)', 'T1_none'), ('CMoNet (Gate)', 'T3_gate')):
    s10 += block(title, g, ROWS if g == 'T2_gcca' else ROWS[:-1])
save('TableS10', pd.DataFrame(s10, columns=HC))
save('TableS11', pd.DataFrame(block('CGCNN', 'C_cgcnn', CG), columns=HC))
GRAPH = ['lr', 'weight_decay', 'batch_size', 'dropout', 'atom_fea_len', 'n_conv', 'graph_hidden_dim', 'embed_dim', 'fusion_hidden_dim']
GRID = ['lr', 'weight_decay', 'batch_size', 'dropout', 'grid_hidden_dim', 'embed_dim', 'fusion_hidden_dim']
s15 = []
for title, g, only in (('w/o grid and Graph only', 'T4_nogrid', GRAPH), ('Graph only w/o charge', 'T7_graphonly_nochg', GRAPH),
                       ('w/o graph and Grid only', 'T5_nograph', GRID), ('w/o charge (GCCA)', 'T8_nochg_gcca', None),
                       ('w/o charge (Mean)', 'T6_nochg_mean', None)):
    s15 += block(title, g, ROWS if g == 'T8_nochg_gcca' else ROWS[:-1], only)
save('TableS15', pd.DataFrame(s15, columns=HC))
pd.DataFrame(SRCS).to_csv(OUT / 'hyperparameter_sources.csv', index=False)
print('wrote hyperparameter_sources.csv')
