# predictions

**Paper:** input of most analyses

Test predictions of every run, one row per run and test structure: `model`, `split` (0–4), `seed`, `mof_id`, `group_id`,
`y_true` (label), `score` (predicted log<sub>10</sub> K<sub>H</sub>), `log10_KH` (reference value).

Files:
- `predictions_group_cv.csv`: the grouped splits (all models of Tables 1, 2)
- `predictions_ungrouped.csv`: the ungrouped splits (Figure 4)
- `predictions_charge_control.csv`: Graph only with other charge inputs (Table S17)
- `predictions_inventory.csv`: number of rows, runs and structures of each model in each file

Code: `make_predictions.py`.
