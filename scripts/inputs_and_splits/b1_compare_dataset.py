#!/usr/bin/env python3
"""Instruction 17, step 1: paper noOMS dataset (MEFNet_package, 2,611) vs the v3 bundle (2,674).
Checks: added 65 / removed 2 vs the bundle lists; for the common structures: binary label (id_prop), log10 K_H
(paper fig1_data 'K_H(mmol/g) Pa)' vs bundle labels_logKH.csv), mofid-v1 / mofid-v2 (paper ASR_data_without_error_unlabeled_OMS
vs bundle mofid_v3_noOMS.csv); 65 added: label vs log10 K_H > -3, list values vs dataset tables;
PACMAN charges in the 65 CIFs: _atom_site_charge column present, one numeric value per atom, same header layout as the
package CIFs (data/cifs, the graph-input CIFs), charge sum per cell. Output: checks/b1_*.csv, b1_summary.json"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); P = ROOT / 'MEFNet_package/data'
S = ROOT / 'revision/stageB_input'; B = S / 'mefnet_v3_stageB_20261125'; O = S / 'checks'; O.mkdir(exist_ok=True)
out = {}
p_lab = pd.read_csv(P / 'dataset/id_prop_noOMS_binary.csv').set_index('coreid').KH_Label
v_lab = pd.read_csv(B / 'dataset/id_prop_noOMS_binary.csv').set_index('coreid').KH_Label
add = pd.read_csv(B / 'lists/added_65_vs_paper.csv'); rem = pd.read_csv(B / 'lists/removed_2_vs_paper.csv')
A_, R_ = set(v_lab.index) - set(p_lab.index), set(p_lab.index) - set(v_lab.index)
out.update(n_paper=len(p_lab), n_v3=len(v_lab), n_common=len(set(p_lab.index) & set(v_lab.index)), n_added=len(A_), n_removed=len(R_),
           added_matches_list=A_ == set(add.coreid), removed_matches_list=R_ == set(rem.coreid), removed=sorted(R_))
C = sorted(set(p_lab.index) & set(v_lab.index))
out['label_mismatch_common'] = int((p_lab[C] != v_lab[C]).sum())
pk = pd.read_csv(P / 'dataset/fig1_data.csv').set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
vk = pd.read_csv(B / 'splits/noOMS/split_8_1_1/labels_logKH.csv').set_index('mof_id').log_KH
d = np.abs(np.log10(pk[C]) - vk[C]); out['log10KH_max_abs_diff_common'] = float(d.max()); out['log10KH_n_diff_gt_1e-9'] = int((d > 1e-9).sum())
pm = pd.read_csv(P / 'dataset/ASR_data_without_error_unlabeled_OMS.csv').set_index('coreid')[['mofid-v1', 'mofid-v2']]
vm = pd.read_csv(B / 'mofid/mofid_v3_noOMS.csv').set_index('coreid')
mm = []
for c in ('mofid-v1', 'mofid-v2'):
    a, b = pm.loc[C, c].fillna('<NA>').astype(str), vm.loc[C, c].fillna('<NA>').astype(str)
    out[f'{c}_mismatch_common'] = int((a != b).sum()); mm += [dict(coreid=i, col=c, paper=a[i], v3=b[i]) for i in a.index[a != b]]
pd.DataFrame(mm).to_csv(O / 'b1_mofid_mismatch_common.csv', index=False)
out['in_paper_flag_ok'] = bool((vm.in_paper_noOMS == vm.index.isin(p_lab.index).astype(int)).all())
# 65 added
a = add.set_index('coreid')
out['added_label_vs_logKH_ok'] = bool(((a.log10_KH > -3).astype(int) == a.KH_Label_binary).all())
out['added_label_vs_idprop_ok'] = bool((a.KH_Label_binary == v_lab[a.index]).all())
out['added_logKH_vs_labels_logKH_max_diff'] = float(np.abs(a.log10_KH - vk[a.index]).max())
out['added_mofid_v1_vs_mofid_csv_ok'] = bool((a['mofid-v1'].fillna('') == vm.loc[a.index, 'mofid-v1'].fillna('')).all())
out['added_cif_files_present'] = int(sum((B / 'cifs_added65' / f).exists() for f in a.cif_file))
out['added_cif_name_is_coreid'] = bool((a.cif_file == a.index + '.cif').all())
out['added_label_counts'] = a.KH_Label_binary.value_counts().to_dict()
# PACMAN charges


def cif_info(path):
    L = path.read_text().splitlines(); cols, rows, i = [], [], 0
    while i < len(L):
        if L[i].strip() == 'loop_':
            j = i + 1; cc = []
            while j < len(L) and L[j].strip().startswith('_'):
                cc.append(L[j].strip()); j += 1
            if '_atom_site_label' in cc:
                cols = cc; k = j
                while k < len(L) and L[k].strip() and not L[k].strip().startswith(('_', 'loop_')):
                    rows.append(L[k].split()); k += 1
                break
            i = j
        else:
            i += 1
    q = [float(r[cols.index('_atom_site_charge')]) for r in rows] if '_atom_site_charge' in cols else []
    head = [l.split()[0] for l in L if l.startswith('_') and not l.startswith('_atom_site')]
    return dict(n_atoms=len(rows), has_charge='_atom_site_charge' in cols, n_charge=len(q), charge_sum=float(np.sum(q)) if q else np.nan,
                atom_cols='|'.join(cols), header_keys='|'.join(sorted(set(head))), pacman_tag=bool(re.search('PACMAN', path.read_text(), re.I)))


I = pd.DataFrame([dict(coreid=c, **cif_info(B / 'cifs_added65' / f'{c}.cif')) for c in a.index])
ref = pd.DataFrame([dict(coreid=c, **cif_info(P / 'cifs' / f'{c}.cif')) for c in C[:200]])
I.to_csv(O / 'b1_cif65_charges.csv', index=False)
out.update(cif65_with_charge=int(I.has_charge.sum()), cif65_charge_per_atom_ok=int((I.n_charge == I.n_atoms).sum()),
           cif65_max_abs_charge_sum=float(I.charge_sum.abs().max()),
           cif65_atom_cols_same_as_package=bool(set(I.atom_cols) <= set(ref.atom_cols)), package_atom_cols=sorted(set(ref.atom_cols)),
           cif65_atom_cols=sorted(set(I.atom_cols)), cif65_pacman_tag=int(I.pacman_tag.sum()), package_pacman_tag_of_200=int(ref.pacman_tag.sum()),
           package_max_abs_charge_sum_200=float(ref.charge_sum.abs().max()))
json.dump(out, open(O / 'b1_summary.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
