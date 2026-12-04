#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/section_numbers.py. Changes only: v3 noOMS 2,674 dataset
(stageB_input bundle dataset/ASR_data_without_error_unlabeled_OMS.csv = the 2,674 noOMS rows, checked), groups_2676 on the
2,674, labels_v3, stage B runs (results.json n_params) and splits (split_other/ungrouped); missing runs skipped.
Prints JSON to stdout and writes param_counts.csv next to the other R36 outputs.]
3.1  groups holding both classes. F1 structures with zero accessible surface area.
3.2  trainable parameters (results.json n_params) per model and split.
3.3  majority-class baseline counting each MOF (material = (group_id, label)) once, and per structure.
3.4  ungrouped split: share of test MOFs with a duplicate (same group) in training/validation, computed independently
     of paper_extras_B.py and compared with its leakage_material.json."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import glob, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as _O, GA, DS_V3, RUNS, UNGD, LAB, FOLDS   # noqa: E402

AO = _O / 'main_comparison/analysis'
A = GA.set_index('coreid')
assert (A.KH_Label_binary == A.index.map(LAB)).all()
D = pd.read_csv(DS_V3 / 'ASR_data_without_error_unlabeled_OMS.csv').set_index('coreid')
assert set(D.index) == set(A.index); D = D.loc[A.index]
out = {}
g = A.group_id; y = A.KH_Label_binary
nlab = y.groupby(g).nunique(); size = g.value_counts(); mixed = nlab[nlab > 1].index
out['3.1'] = dict(groups_both_classes=int(len(mixed)), structures_in_them=int(size[mixed].sum()))
out['figure1'] = dict(zero_accessible_surface_area=int((D['ASA (m2/g)'] == 0).sum()))
par = {}
for name, pat in [('CMoNet (GCCA)', 'group/best_gcca_f{k}_s*'), ('CMoNet (Mean)', 'group/best_none_f{k}_s*'),
                  ('CMoNet (Gate)', 'group/best_gate_f{k}_s*'), ('CGCNN', 'cgcnn/cgcnn_f{k}_s*'),
                  ('MOFormer', 'moformer/moformer_f{k}_s*'), ('PMTransformer', 'pmt/pmt_f{k}_s*')]:
    v = [sorted({json.load(open(f))['n_params'] for f in glob.glob(str(RUNS / pat.format(k=k)) + '/results.json')
                 if __import__('re').fullmatch(r'.*_s\d+', Path(f).parent.name)   # instruction 28: not *_incomplete_tuning_* / *.oom_*
                 if json.load(open(f)).get('n_params') is not None}) for k in FOLDS]
    if not any(v):
        print(f'[skip] 3.2 {name}: no finished run', file=sys.stderr); continue
    par[name] = dict(per_split=[(x[0] if len(x) == 1 else x) if x else None for x in v],
                     min=min(min(x) for x in v if x), max=max(max(x) for x in v if x))
out['3.2_trainable_parameters'] = par
pd.DataFrame([{'split': k + 1, **{m: par[m]['per_split'][k] for m in par}} for k in FOLDS]).to_csv(AO / 'param_counts.csv', index=False)
units = A.reset_index().drop_duplicates(['group_id', 'KH_Label_binary'])
out['3.3_majority_baseline'] = dict(n_materials=int(len(units)), hydrophobic_share_materials=round(float((units.KH_Label_binary == 0).mean()), 4),
                                    hydrophobic_share_structures=round(float((y == 0).mean()), 4))
n_with = n_tot = 0
for k in FOLDS:
    s = json.load(open(UNGD / f'split_fold{k}.json'))
    seen = set(g[s['train'] + s['val']])
    te = A.loc[s['test']].reset_index().drop_duplicates(['group_id', 'KH_Label_binary'])
    n_tot += len(te); n_with += int(te.group_id.isin(seen).sum())
lm = AO / 'leakage_material.json'
pe = json.load(open(lm)).get('share_test_MOFs_with_duplicate') if lm.exists() else None
out['3.4_duplicate_share'] = dict(n_with=n_with, n_total=n_tot, share=round(n_with / n_tot, 4), paper_extras=pe,
                                  same_as_paper_extras=(pe is not None and n_with == pe['n_with'] and n_tot == pe['n_total']),
                                  note='paper_extras counts only the ungrouped folds with a finished run' if pe and len(pe.get('ungrouped_folds', [])) < 5 else '')
print(json.dumps(out, indent=1, ensure_ascii=False))
