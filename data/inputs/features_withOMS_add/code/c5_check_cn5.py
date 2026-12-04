#!/usr/bin/env python3
"""withOMS step 5 check: CrystalNets SingleNodes + formula of 5 of the 65, re-run from the withOMS bundle CIFs, vs the
instruction 18 outputs (grouping_cn/cn_65, formula_features_65.csv). Output: withOMS_check/c5_cn_check5.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import pandas as pd
S = legacy('revision/stageB_input'); G = S / 'grouping_cn'; O = G / 'groups_withOMS'
rd = lambda fs: pd.concat([pd.read_csv(f, sep='\t', dtype=str, keep_default_na=False) for f in fs]).set_index('coreid')
ref, new = rd(sorted((G / 'cn_65').glob('out_*.tsv'))), rd([O / 'cn_check5/out_00.tsv'])
fr, fn = pd.read_csv(G / 'formula_features_65.csv').set_index('coreid'), pd.read_csv(O / 'formula_features_check5.csv').set_index('coreid')
ids = (O / 'check5_ids.txt').read_text().split()
R = pd.DataFrame([dict(coreid=i, **{f'same_{c}': ref.at[i, c] == new.at[i, c] for c in ('n_subnets', 'status', 'name', 'genome', 'result_string', 'exception')},
                       same_formula=fr.reduced_formula[i] == fn.reduced_formula[i], same_natoms=int(fr.natoms[i]) == int(fn.natoms[i])) for i in ids])
R.to_csv(S / 'withOMS_check/c5_cn_check5.csv', index=False); print(R.to_string(index=False)); print('ALL SAME' if R.drop(columns='coreid').all().all() else 'MISMATCH')
n = rd(sorted((O / 'cn_163').glob('out_*.tsv'))); f = pd.read_csv(O / 'formula_features_163.csv')
print('cn_163 rows', len(n), 'exceptions', int((n.exception != '').sum()), 'status', pd.Series(';'.join(n.status).split(';')).value_counts().to_dict(),
      '| formula rows', len(f), 'errors', int(f.error.notna().sum()))
