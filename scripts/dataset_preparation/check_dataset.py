"""Check the final dataset (2,611 non-OMS labelled structures) against the counts of the manuscript.
Run from the package root:  python -I code/0_dataset_preparation/check_dataset.py > results/analysis/check_dataset.txt
The filtering itself (ASR 8,857 -> CR-checker 6,272 -> labelled 4,906 -> non-OMS 2,611) was done on another server; its scripts and
intermediate tables are not in this repository. Only the last table is in the package (data/raw)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import pandas as pd

PKG = legacy('MEFNet_package')
d = pd.read_csv(PKG / 'data/dataset/ASR_data_without_error_unlabeled_OMS.csv')
lab = pd.read_csv(PKG / 'data/dataset/labels_KH_Label_binary.csv').set_index('mof_id').label
cifs = {p.stem for p in (PKG / 'data/cifs').glob('*.cif')}
out = dict(
    n_structures=len(d), unique_coreid=int(d.coreid.nunique()),
    hydrophobic_0=int((d.KH_Label_binary == 0).sum()), hydrophilic_1=int((d.KH_Label_binary == 1).sum()),
    has_OMS=d['Has OMS'].value_counts().to_dict(),
    KH_Classes=d.KH_Classes.value_counts().to_dict(),
    binary_from_classes='0 = weak + superweak; 1 = strong + strong_high_loading + superstrong_high_loading',
    binary_consistent_with_classes=bool(((d.KH_Classes.isin(['weak', 'superweak'])).astype(int) == 1 - d.KH_Label_binary).all()),
    labels_file_matches_table=bool((lab.loc[d.coreid].to_numpy() == d.KH_Label_binary.to_numpy()).all() and len(lab) == len(d)),
    cif_files=len(cifs), cifs_match_table=cifs == set(d.coreid),
    charge_scheme=d.Charge.value_counts().to_dict(),
    arithmetic_check={'6272 - 1366 unlabelled': 6272 - 1366, '4906 - 2295 OMS': 4906 - 2295},
)
print(json.dumps(out, indent=1, ensure_ascii=False))
