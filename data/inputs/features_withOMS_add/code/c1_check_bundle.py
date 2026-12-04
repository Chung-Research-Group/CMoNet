#!/usr/bin/env python3
"""withOMS step 1-2: MANIFEST (size, sha256), lists vs CIFs, README claims, comparison with the paper 4,906 (R33_oms labels)
and the stage B 65; PACMAN charges of the 228 (cif_info as in code/b1_compare_dataset.py, plus finiteness).
Also: the 65 bundle CIFs vs stage B cifs_added65 (bytes). Output: withOMS_check/c1_*"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import hashlib, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = legacy(''); S = ROOT / 'revision/stageB_input'; W = S / 'withOMS_bundle/mefnet_v3_withOMS_add_20261126'
B = S / 'mefnet_v3_stageB_20261125'; R33 = ROOT / 'revision/R33_oms'; O = S / 'withOMS_check'; P = ROOT / 'MEFNet_package/data'
out = {}
M = pd.read_csv(W / 'MANIFEST.tsv', sep='\t')
bad = [p for p, b, h in zip(M.path, M.bytes, M.sha256) if not (W / p).is_file() or (W / p).stat().st_size != b or hashlib.sha256((W / p).read_bytes()).hexdigest() != h]
allf = sorted(str(p.relative_to(W)) for p in W.rglob('*') if p.is_file())
out.update(manifest_rows=len(M), manifest_bad=bad, files_not_in_manifest=sorted(set(allf) - set(M.path) - {'MANIFEST.tsv'}))
a = pd.read_csv(W / 'lists/added_228_withOMS_vs_paper.csv').set_index('coreid'); r = pd.read_csv(W / 'lists/removed_2_withOMS_vs_paper.csv').set_index('coreid')
cifs = sorted(p.stem for p in (W / 'cifs_added').glob('*.cif'))
out.update(n_added=len(a), n_removed=len(r), n_cifs=len(cifs), cifs_eq_list=cifs == sorted(a.index), cif_file_is_coreid=bool((a.cif_file == a.index + '.cif').all()),
           has_oms=a.Has_OMS.value_counts().to_dict(), in_v3_noOMS=a.in_v3_noOMS.value_counts().to_dict(),
           oms_no_eq_in_v3_noOMS=bool(((a.Has_OMS == 'No') == (a.in_v3_noOMS == 1)).all()), in_paper_noOMS_added=a.in_paper_noOMS.value_counts().to_dict(),
           label_counts=a.KH_Label_binary.value_counts().to_dict(),
           label_eq_logKH_gt_m3=bool(((a.log10_KH > -3).astype(int) == a.KH_Label_binary).all()), any_logKH_eq_m3=bool((a.log10_KH == -3).any()),
           log10_consistent=float(np.abs(np.log10(a.K_H_mmol_g_Pa) - a.log10_KH).max()))
pl = pd.read_csv(R33 / 'labels_withOMS_binary.csv').set_index('mof_id').label
a65 = pd.read_csv(B / 'lists/added_65_vs_paper.csv').set_index('coreid')
v3 = pd.read_csv(B / 'dataset/id_prop_withOMS_binary.csv').set_index('coreid').KH_Label
out.update(paper_n=len(pl), added_in_paper=int(a.index.isin(pl.index).sum()), removed_in_paper=int(r.index.isin(pl.index).sum()),
           removed_labels_vs_paper=int((pl[r.index] != r.KH_Label_binary).sum()),
           noOMS65_eq_stageB65=sorted(a.index[a.in_v3_noOMS == 1]) == sorted(a65.index),
           stageB65_values_equal=bool((a65.loc[a.index[a.in_v3_noOMS == 1], ['KH_Label_binary', 'K_H_mmol_g_Pa']].values == a.loc[a.index[a.in_v3_noOMS == 1], ['KH_Label_binary', 'K_H_mmol_g_Pa']].values).all()),
           v3_withOMS_n=len(v3), final_n=len(pl) - len(r) + len(a),
           final_eq_v3_withOMS_ids=sorted(set(pl.index) - set(r.index) | set(a.index)) == sorted(v3.index),
           v3_labels_eq_paper_common=int((v3[sorted(set(pl.index) - set(r.index))] != pl[sorted(set(pl.index) - set(r.index))]).sum()),
           v3_labels_eq_bundle_added=int((v3[a.index] != a.KH_Label_binary).sum()))
# the 65: bundle CIF vs stage B cifs_added65
i65 = sorted(a65.index)
out['cif65_byte_identical'] = int(sum((W / 'cifs_added' / f'{i}.cif').read_bytes() == (B / 'cifs_added65' / f'{i}.cif').read_bytes() for i in i65))


def cif_info(path):  # as code/b1_compare_dataset.py, + finite check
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
    return dict(n_atoms=len(rows), has_charge='_atom_site_charge' in cols, n_charge=len(q), n_finite=int(np.isfinite(q).sum()) if q else 0,
                charge_sum=float(np.sum(q)) if q else np.nan, atom_cols='|'.join(cols), row_len_ok=all(len(x) == len(cols) for x in rows),
                pacman_tag=bool(re.search('PACMAN', path.read_text(), re.I)))


I = pd.DataFrame([dict(coreid=c, Has_OMS=a.Has_OMS[c], **cif_info(W / 'cifs_added' / f'{c}.cif')) for c in a.index]); I.to_csv(O / 'c1_cif228_charges.csv', index=False)
ref = pd.read_csv(S / 'checks/b1_cif65_charges.csv')
out.update(cif228_with_charge=int(I.has_charge.sum()), cif228_charge_per_atom_ok=int(((I.n_charge == I.n_atoms) & (I.n_finite == I.n_atoms) & I.row_len_ok & (I.n_atoms > 0)).sum()),
           cif228_max_abs_net_charge=float(I.charge_sum.abs().max()), cif228_max_abs_net_charge_OMS163=float(I.charge_sum[I.Has_OMS == 'Yes'].abs().max()),
           cif228_atom_cols=sorted(set(I.atom_cols)), cif228_atom_cols_same_as_stageB65=bool(set(I.atom_cols) <= set(ref.atom_cols)),
           cif228_pacman_tag=int(I.pacman_tag.sum()))
json.dump(out, open(O / 'c1_summary.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
