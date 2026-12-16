# configs

Hyperparameters of every run in `results/runs/`.

| Folder | Content |
|---|---|
| `regression/params_tuned/` | Tuned parameters per study `tune_<model>_f<k>` (100 completed Optuna trials per split) |
| `regression/params_runs/` | Parameter file of each training run (`source` = the study it comes from), by split type: `group`, `ungrouped`, `time`, `withoms` |
| `regression/gcca_main/` | Run files of the further CMoNet (GCCA, graph-conditioned cross-attention) runs (w/o charge, w/o volume, ungrouped, deposition year, with open metal sites (OMS), without Ln/Y/Sc) and the tuned parameters of GCCA w/o charge (T8) |
| `regression/tune_summary/` | Best validation ROC-AUC (area under the receiver operating characteristic curve) of every study |
| `regression/lnysc/` | Runs without Ln/Y/Sc structures |
| `regression/bench_other/` | Benchmarks on the ungrouped and deposition-year splits |
| `classification_vs_regression/` | Classifier versions of all models (Supporting Information (SI) Table S6; trained with `paper/training/train_classifier.py`) |
| `mask_grid/` | Grid branch with the accessibility mask only |
| `time_split_control/` | Old-to-new control for the deposition-year split |

Study names: T1 = CMoNet (Mean), T2 = CMoNet (GCCA), T3 = CMoNet (Gate), T4 = w/o grid (Graph only), T5 = w/o graph,
T6 = Mean w/o charge, T7 = Graph only w/o charge, T8 = GCCA w/o charge, C = CGCNN (crystal graph convolutional neural network).

Run files ending in `_bs128x2` or `_bs64x2` use the same parameters with gradient accumulation (2 micro batches of
128 or 64), for runs that did not fit in GPU memory with the full batch.
