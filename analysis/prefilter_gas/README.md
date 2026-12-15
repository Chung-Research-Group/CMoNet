# prefilter_gas

**Manuscript:** Table S21 (screening for hydrophobic MOFs), Section 3.2

Screening for gas separation under humid conditions: MOFs predicted hydrophilic are skipped, with the threshold
chosen on the validation set for a target recall of hydrophobic MOFs; number of skipped simulations and missed
hydrophobic MOFs. The stored runs keep test predictions only, so the validation predictions were computed again from
the saved weights (`val_predictions/`); `check_test_repredict_vs_stored.csv` compares the recomputed test predictions
with the stored ones (largest difference 0.0015 in log<sub>10</sub> K<sub>H</sub>; 1 class change in 15 runs, from GPU non-determinism).

Files:
- `check_test_repredict_vs_stored.csv`
- `normal_approx.json`
- `recall_target_per_run.csv`
- `recall_target_summary.csv`
- `skip_curve.png`
- `skip_curve_per_run.csv`
- `skip_curve_summary.csv`
- `three_way_per_run.csv`
- `three_way_summary.csv`
- `t_hi_inf/`
  - `t_hi_inf/t_hi_inf_per_split.csv`
- `val_predictions/` (30 files)
