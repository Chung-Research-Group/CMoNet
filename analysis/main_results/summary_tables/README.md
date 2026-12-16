# summary_tables

**Paper:** Tables S16, S17, S22, S23, Figure S8; the regression metrics of Section 2.4

Tables of the additional experiments, from the test predictions of the runs.

Files:
- `table1_with_regression_metrics.csv`, `table2_with_regression_metrics.csv`: Tables 1 and 2 with the regression metrics
  of log<sub>10</sub> K<sub>H</sub> (mean absolute error (MAE), root-mean-square error (RMSE), R², Spearman), three decimals
- `per_run.csv`, `per_split.csv`, `per_split_auc.csv`, `summary_numeric.csv`: metrics of all grouped-split models per
  run, per split, and as mean and standard deviation (SD)
- `table_s17_charge_inputs.csv`, `charge_controls_per_run.csv`, `charge_controls_nb_tests.csv`: Graph only with PACMAN,
  element-mean, shuffled and extended charge equilibration (EQeq) charges and without charges (Table S17)
- `table_s22_time_split.csv`, `time_per_run.csv`, `time_bootstrap_pairs.csv`: deposition-year split (Table S22): metrics
  per seed, mean (SD) over the seeds, change from the grouped splits, and differences between models with bootstrap 95%
  intervals over the test MOFs (2,000 resamples)
- `table_s23_oms_lnysc.csv`, `oms_lnysc_per_run.csv`, `lnysc_removed_tests.csv`, `lnysc_removed_highKH_share.csv`:
  training with open-metal-site structures and removing Ln, Y and Sc (Table S23); share of Ln/Y/Sc structures among
  those with log<sub>10</sub> K<sub>H</sub> > 0 and > 2
- `ungrouped_split.csv`, `ungrouped_per_run.csv`: grouped against ungrouped splits (Figure S8)

Code: `make_summary_tables.py`.
