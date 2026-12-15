# pooling_selection

**Paper:** Table S3, Section 2.3 (choice of GCCA)

Validation and test ROC-AUC of the three pooling strategies of CMoNet (Mean, Gate, GCCA) in each split, at the epoch
kept for each run. The main model was chosen by the validation ROC-AUC.

Files:
- `per_split.csv`: split averages and ranks
- `summary.csv`: mean and SD over the splits and runs, mean ranks, number of first places
- `tests.csv`: pairwise differences (corrected t-test, 95% intervals)
- `per_run.csv`, `per_run_ranked.csv`: values of every run (`tune_val_auc`: best validation ROC-AUC of the tuning study)

Code: `pooling_selection.py`.
