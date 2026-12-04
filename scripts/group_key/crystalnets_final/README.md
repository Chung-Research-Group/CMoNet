# Final group rule (2026-11-11, built from scratch, no training)
Rule: see the docstring of make_final_groups.py. Inputs: ../full_single/out_*.tsv (CrystalNets 1.2.0 SingleNodes, all 2611),
cv5_work/dupcheck/features.csv (reduced formula), the dataset CSV (Metal Types, mofid-v1/v2, refcode), ../regroup/keylib.py (V2_FIX=1).
- make_final_groups.py -> split_assignment_final.csv (comparison), split_assignment_new.csv (training; same row order as
  split_assignment.csv, no old group_id / split columns), mofid_drop_counts.json, _final_keys.pkl
- report_final.py -> report_final.txt, split_old_groups.csv, leakage_old_splits.csv
- loader_check/check_loaders.py: CPU check of MEFNet create_dataloaders (32-structure sample of cv5 fold0) and the
  load_groups of CGCNN / MOFormer / PMT / aggregate_cv on split_assignment_new.csv: ALL OK.
key_coverage (new): v1 / v2 / v1+v2 = MOFid keys used; '+formula' = also linked to a MOFid-less structure by formula key;
  formula = no valid MOFid (formula key only).
