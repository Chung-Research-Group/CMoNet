#!/usr/bin/env python3
"""Instruction 20: stage B data folder (v3 noOMS 2,674 = paper 2,611 - 2 removed + 65 added). Nothing is copied:
  graphs_v3_all/<id>.npz      symlinks -> revision/inputs_v2/graphs (2,609) | stageB_input/features_65/graphs (65)
  grids: stageB_input/grids_v3_all (symlinks, instruction 17)
  labels_v3.csv   mof_id,label   (bundle id_prop_noOMS_binary.csv)
  target_v3.csv   coreid,K_H(mmol/g) Pa)  (paper fig1_data.csv values for the 2,609; bundle added_65 K_H_mmol_g_Pa for the 65;
                  checked against the bundle labels_logKH.csv, max |diff of log10| asserted < 1e-9; label <=> log10 K_H > -3)
  cgcnn_root/     id_prop.csv (headerless, v3 labels), atom_init.json (identical file of the paper cgcnn_root),
                  _graph_cache/ symlinks (paper cache 2,609 | features_65 cache 65) + meta.json (same settings, n 2,674)
  group file: stageB_input/grouping_cn/groups_2676/split_assignment_new.csv (CrystalNets, paper rule; 2 removed included)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = legacy(''); REV = ROOT / 'revision'; S = REV / 'stageB_input'; B = S / 'mefnet_v3_stageB_20261125'
D = REV / 'stageB/data'; CG = ROOT / 'cv5_work/MEFNet_classifier/3_Benchmark/1_CGCNN/data/cgcnn_root'
L = pd.read_csv(S / 'lists/v3_noOMS_2674.csv'); add = set(L.coreid[L.added]); ids = sorted(L.coreid); assert len(ids) == 2674
lab = pd.read_csv(B / 'dataset/id_prop_noOMS_binary.csv').set_index('coreid').KH_Label.astype(int)
pd.DataFrame(dict(mof_id=ids, label=[int(lab[i]) for i in ids])).to_csv(D / 'labels_v3.csv', index=False)
f1 = pd.read_csv(ROOT / 'MEFNet_package/data/dataset/fig1_data.csv').set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
a = pd.read_csv(B / 'lists/added_65_vs_paper.csv').set_index('coreid').K_H_mmol_g_Pa.astype(float)
kh = pd.Series({i: (a[i] if i in add else f1[i]) for i in ids})
lk = pd.read_csv(B / 'splits/noOMS/split_8_1_1/labels_logKH.csv').set_index('mof_id').log_KH
assert float(np.abs(np.log10(kh) - lk[kh.index]).max()) < 1e-9
assert ((np.log10(kh) > -3).astype(int) == lab[kh.index]).all() and not (np.log10(kh) == -3).any()
pd.DataFrame({'coreid': ids, 'K_H(mmol/g) Pa)': [kh[i] for i in ids]}).to_csv(D / 'target_v3.csv', index=False)
for sub, src_old, src_new in (('graphs_v3_all', REV / 'inputs_v2/graphs', S / 'features_65/graphs'),
                              ('cgcnn_root/_graph_cache', CG / '_graph_cache', S / 'features_65/cgcnn_root/_graph_cache')):
    (D / sub).mkdir(parents=True, exist_ok=True)
    for i in ids:
        src = (src_new if i in add else src_old) / f'{i}.npz'; dst = D / sub / f'{i}.npz'; assert src.exists(), src
        if not dst.is_symlink():
            os.symlink(src, dst)
m = json.loads((CG / '_graph_cache/meta.json').read_text()); m2 = json.loads((S / 'features_65/cgcnn_root/_graph_cache/meta.json').read_text())
assert {k: v for k, v in m.items() if k != 'n_structures'} == {k: v for k, v in m2.items() if k != 'n_structures'}
(D / 'cgcnn_root/_graph_cache/meta.json').write_text(json.dumps(dict(m, n_structures=len(ids), note='stage B: symlinks to the paper cache (2,609) and features_65 (65)'), indent=2))
pd.DataFrame(dict(a=ids, b=[int(lab[i]) for i in ids])).to_csv(D / 'cgcnn_root/id_prop.csv', index=False, header=False)
os.path.exists(D / 'cgcnn_root/atom_init.json') or os.symlink(CG / 'atom_init.json', D / 'cgcnn_root/atom_init.json')
print('labels', len(ids), 'hydrophilic', int(lab[ids].sum()), '| graphs', len(list((D / 'graphs_v3_all').glob('*.npz'))),
      '| cgcnn cache', len(list((D / 'cgcnn_root/_graph_cache').glob('*.npz'))))
