"""Section 2.1 numbers of the grouping. Run from the package root:
  python -I code/1_grouping/grouping_stats.py [group_file] > results/analysis/grouping_stats.txt
MOFid 'topology unknown' = key_coverage 'topology_unknown' of the previous (MOFid-topology) group file
data/splits/legacy/split_assignment_old.csv, i.e. the structures whose MOFid topology could not be used."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import sys
from pathlib import Path
import pandas as pd

PKG = legacy('MEFNet_package')
a = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else PKG / 'data/splits/split_assignment_new.csv')
old = pd.read_csv(PKG / 'data/splits/legacy/split_assignment_old.csv').set_index('coreid').loc[a.coreid]
n = len(a)
genome = a.topology_sn.str.contains('genome(', regex=False)
sz = a.group_id.value_counts()
lab = a.groupby('group_id').KH_Label_binary.nunique()
out = {
    'n_structures': n,
    'hydrophobic_0': int((a.KH_Label_binary == 0).sum()), 'hydrophilic_1': int((a.KH_Label_binary == 1).sum()),
    'crystalnets_topology_assigned': int(a.topology_sn.ne('').sum()),
    'topology_rcsr_name_only': int((~genome).sum()), 'topology_with_genome': int(genome.sum()),
    'mofid_topology_unknown': int((old.key_coverage == 'topology_unknown').sum()),
    'mofid_topology_unknown_frac': round(float((old.key_coverage == 'topology_unknown').mean()), 4),
    'no_valid_mofid_formula_key': int((a.key_coverage == 'formula').sum()),
    'key_coverage': a.key_coverage.value_counts().to_dict(),
    'n_groups': int(len(sz)), 'singleton_groups': int((sz == 1).sum()),
    'singleton_frac_of_groups': round(float((sz == 1).mean()), 4),
    'largest_groups': [dict(group_id=int(g), size=int(s), metal=a[a.group_id == g].metal_types.iloc[0],
                            topology=a[a.group_id == g].topology_sn.iloc[0],
                            example=a[a.group_id == g].coreid.iloc[0]) for g, s in sz.head(3).items()],
    'groups_with_both_labels': int((lab > 1).sum()),
    'structures_in_groups_with_both_labels': int(sz[lab[lab > 1].index].sum()),
}
print(json.dumps(out, indent=1))
