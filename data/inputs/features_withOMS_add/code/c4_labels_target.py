#!/usr/bin/env python3
"""withOMS step 4: labels and regression targets of the 5,132 (paper R33 4,906 - 2 removed + 228 added).
  labels_withOMS_5132.csv  mof_id,label  (R33_oms/labels_withOMS_binary.csv for the 4,904; bundle KH_Label_binary for the 228)
  target_withOMS.csv       coreid,K_H(mmol/g) Pa)  -- 5,126 rows: 6 paper OMS structures have no K_H in any available
                           source (2 not in ASR_water.csv, 4 with K_H NaN and KH_Classes none there; label only from the internal KH_Classes) and are listed in target_missing_KH.csv  (paper K_H source MEFNet_package/data/raw/ASR_water.csv column
                           'K_H(mmol/g) Pa)' for the 4,904 -- the file fig1_data.csv / make_fig_data.py take K_H from;
                           bundle K_H_mmol_g_Pa for the 228)
Checks: ASR_water vs fig1_data (noOMS paper), vs stage B target_v3.csv, vs bundle (228, if in ASR_water), label <=> log10 K_H > -3
for all 5,132, labels vs the v3 bundle id_prop_withOMS_binary.csv. Output: features_withOMS_add/, withOMS_check/c4_summary.json"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = legacy(''); S = ROOT / 'revision/stageB_input'; F = S / 'features_withOMS_add'
W = S / 'withOMS_bundle/mefnet_v3_withOMS_add_20261126'; B = S / 'mefnet_v3_stageB_20261125'; P = ROOT / 'MEFNet_package/data'
pl = pd.read_csv(ROOT / 'revision/R33_oms/labels_withOMS_binary.csv').set_index('mof_id').label.astype(int)
a = pd.read_csv(W / 'lists/added_228_withOMS_vs_paper.csv').set_index('coreid'); rem = set(pd.read_csv(W / 'lists/removed_2_withOMS_vs_paper.csv').coreid)
keep = sorted(set(pl.index) - rem); ids = sorted(keep + list(a.index)); assert len(ids) == 5132 and len(set(ids)) == 5132
aw = pd.read_csv(P / 'raw/ASR_water.csv'); assert aw.coreid.is_unique
aw = aw.set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
f1 = pd.read_csv(P / 'dataset/fig1_data.csv').set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
tv3 = pd.read_csv(ROOT / 'revision/stageB/data/target_v3.csv').set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
v3 = pd.read_csv(B / 'dataset/id_prop_withOMS_binary.csv').set_index('coreid').KH_Label.astype(int)
miss = [i for i in keep if i not in aw.index or not np.isfinite(aw[i])]
out = dict(paper_kept=len(keep), added=len(a), n=len(ids), paper_kept_missing_in_ASR_water=miss)
idk = [i for i in ids if i not in miss]
lab = pd.Series({i: (int(a.KH_Label_binary[i]) if i in a.index else int(pl[i])) for i in ids})
kh = pd.Series({i: (float(a.K_H_mmol_g_Pa[i]) if i in a.index else float(aw[i])) for i in idk})
c = sorted(set(f1.index) & set(keep)); out['ASR_water_vs_fig1_n'] = len(c); out['ASR_water_vs_fig1_max_abs_log10_diff'] = float(np.abs(np.log10(aw[c]) - np.log10(f1[c])).max())
c = sorted(set(tv3.index) & set(idk)); out['vs_stageB_target_v3_n'] = len(c); out['vs_stageB_target_v3_max_abs_log10_diff'] = float(np.abs(np.log10(kh[c]) - np.log10(tv3[c])).max())
c = sorted(set(aw.index) & set(a.index)); out['added_in_ASR_water'] = len(c)
if c:
    out['added_bundle_vs_ASR_water_max_abs_log10_diff'] = float(np.abs(np.log10(a.K_H_mmol_g_Pa[c].astype(float)) - np.log10(aw[c])).max())
out.update(all_finite_positive=bool(np.isfinite(kh).all() and (kh > 0).all()), label_eq_logKH_gt_m3=int(((np.log10(kh) > -3).astype(int) == lab[idk]).sum()), n_target=len(idk),
           any_logKH_eq_m3=bool((np.log10(kh) == -3).any()), labels_vs_v3_bundle_differ=int((v3[ids] != lab[ids]).sum()) if set(ids) == set(v3.index) else 'id sets differ',
           hydrophilic=int(lab.sum()), hydrophilic_share=round(float(lab.mean()), 4), hydrophilic_added=int(a.KH_Label_binary.sum()))
assert out['label_eq_logKH_gt_m3'] == len(idk) and out['all_finite_positive'] and len(miss) == 6
d = pd.read_csv(ROOT / 'revision/R33_oms/dataset/ASR_data_without_error_unlabeled.csv').set_index('coreid')
pd.DataFrame(dict(coreid=miss, refcode=d.loc[miss, 'refcode'].values, Has_OMS=d.loc[miss, 'Has OMS'].values, KH_Classes_internal=[
    pd.read_csv(P / 'raw/ASR_data_20250124_internal.csv', usecols=['coreid', 'KH_Classes']).set_index('coreid').KH_Classes[i] for i in miss],
    label=lab[miss].values, in_ASR_water=[i in aw.index for i in miss], note='no finite K_H in MEFNet_package/data/raw/ASR_water.csv (or any copy found); label from the internal KH_Classes only')).to_csv(F / 'target_missing_KH.csv', index=False)
pd.DataFrame(dict(mof_id=ids, label=lab[ids].values)).to_csv(F / 'labels_withOMS_5132.csv', index=False)
pd.DataFrame({'coreid': idk, 'K_H(mmol/g) Pa)': kh[idk].values}).to_csv(F / 'target_withOMS.csv', index=False)
json.dump(out, open(S / 'withOMS_check/c4_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
