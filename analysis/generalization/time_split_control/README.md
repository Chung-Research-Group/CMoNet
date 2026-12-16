# time_split_control

**Paper:** Table S22 (control with a held-out set of older MOFs), Section 3.5

The MOFs first deposited before 2019 were split into five parts stratified by label; one part (401 structures, 232 MOFs)
was held out, and the models were trained on the rest and tested on the held-out older MOFs ("old → old") and on the
454 newer MOFs of the deposition-year split ("old → new"). Graph only was also trained and tested on the newer MOFs alone
by five-fold cross-validation ("new → new"). Splits: `data/splits/time_split_control/`.

Files:
- `old_old_vs_old_new.csv`: ROC-AUC (area under the receiver operating characteristic curve) on the older and the newer MOFs, difference and bootstrap 95% interval
- `old_per_seed.csv`: the same per seed
- `new_new_graphonly_per_fold.csv`, `new_new_graphonly_summary.json`: Graph only trained on the newer MOFs (ROC-AUC 0.74)
- `desc_i_near_threshold.csv`: share of structures within 0.5 log units of the threshold among the older and newer MOFs
- `desc_ii_linker_overlap.csv`: share of test structures whose linker combination (MOFid-v2) occurs among the older
  training structures

Code: `make_splits.py` (splits), `analyze.py`, `descriptive.py`.
