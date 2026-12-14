# configs

Hyperparameters of every run in `results/runs/`.

| Folder | Content |
|---|---|
| `regression/params_final2/` | Tuned parameters per study `tune_<model>_f<k>` (100 finished Optuna trials per split; used for the final runs) |
| `regression/params_final/` | The same studies before they were completed to 100 trials (kept for the record) |
| `regression/params_exp2/`, `regression/params_exp/` | Parameter file of each training run (`source` = the study it comes from), by split type: `group`, `ungrouped`, `time`, `withoms` |
| `regression/gcca_main/` | The same for the CMoNet (GCCA) main model and its variant without charges |
| `regression/gcca_T8_fill/` | Study of CMoNet (GCCA) without charges and its completion summary |
| `regression/tune_summary/` | Best validation ROC-AUC of every study |
| `regression/lnysc/` | Runs without Ln/Y/Sc structures |
| `regression/bench_other/` | Benchmarks on the ungrouped and deposition-year splits |
| `classification_vs_regression/` | Classifier versions of all models (SI Table S6) |
| `mask_grid/` | Grid branch with the accessibility mask only |
| `time_split_control/` | Old-to-new control for the deposition-year split |

Study names: T1 = CMoNet (Mean), T2 = CMoNet (GCCA), T3 = CMoNet (Gate), T4 = w/o grid (Graph only), T5 = w/o graph,
T6 = Mean w/o charge, T7 = Graph only w/o charge, T8 = GCCA w/o charge, C = CGCNN.
