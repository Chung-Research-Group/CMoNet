# clipping

**Paper:** Section 3.1 (training on log<sub>10</sub> K<sub>H</sub> clipped to [−6, 0]: ROC-AUC (area under the receiver operating characteristic curve) 0.865 against 0.859)

Graph only trained on log<sub>10</sub> K<sub>H</sub> clipped to the range −6 to 0 (`data/target_clip6_0.csv`; 21 structures below
and 119 above), with the hyperparameters of Graph only, compared with Graph only trained on the unclipped target. Runs:
`results/runs/regression/clip6_0/`.

Files:
- `per_run.csv`: metrics of every run; mean absolute error (MAE), root-mean-square error (RMSE) and Spearman are computed against the unclipped log<sub>10</sub> K<sub>H</sub>
  (`mae_stored_target`: against the target the run was trained on)
- `auc_per_split.csv`: ROC-AUC per split (seed mean) of both versions and their difference
- `summary_numeric.csv`: mean and standard deviation (SD) over the five splits

Code: `clipping.py`.
