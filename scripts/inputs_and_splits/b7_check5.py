#!/usr/bin/env python3
"""Instruction 18, step 1 check: CrystalNets SingleNodes and reduced formula of 5 existing structures, re-run with the stage B
commands, vs the paper outputs (MEFNet_package/data/grouping/crystalnets_singlenodes/out_*.tsv, formula_features.csv) and
the resulting topology key vs split_assignment_new.csv topology_sn. Output: checks/b7_check5.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import glob
from pathlib import Path
import pandas as pd
ROOT = legacy(''); PKG = ROOT / 'MEFNet_package'; S = ROOT / 'revision/stageB_input'; O = S / 'grouping_cn'
ids = (O / 'check5_ids.txt').read_text().split()
rd = lambda fs: pd.concat([pd.read_csv(f, sep='\t', dtype=str, keep_default_na=False) for f in fs]).set_index('coreid')
ref, new = rd(sorted(glob.glob(str(PKG / 'data/grouping/crystalnets_singlenodes/out_*.tsv')))), rd([O / 'cn_check5/out_00.tsv'])
fr = pd.read_csv(PKG / 'data/grouping/formula_features.csv').set_index('coreid'); fn = pd.read_csv(O / 'formula_features_check5.csv').set_index('coreid')
sa = pd.read_csv(PKG / 'data/splits/split_assignment_new.csv').set_index('coreid')
topo = lambda r: '+'.join(sorted(set(n if s == 'named' else f'genome({g})' for s, n, g in zip(r.status.split(';'), r['name'].split(';'), r.genome.split(';')))))
rows = []
for i in ids:
    a, b = ref.loc[i], new.loc[i]
    rows.append(dict(coreid=i, **{f'same_{c}': a[c] == b[c] for c in ('n_subnets', 'status', 'name', 'genome', 'result_string')},
                     topo_new=topo(b), topo_paper_key=sa.topology_sn[i], same_topology_key=topo(b) == sa.topology_sn[i],
                     same_formula=fr.reduced_formula[i] == fn.reduced_formula[i], same_natoms=int(fr.natoms[i]) == int(fn.natoms[i])))
R = pd.DataFrame(rows); R.to_csv(S / 'checks/b7_check5.csv', index=False); print(R.to_string(index=False, max_colwidth=40))
