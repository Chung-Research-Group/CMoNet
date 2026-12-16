# Runs without Ln, Y and Sc structures

Parameter files for the runs trained, validated and tested without the 281 Ln/Y/Sc structures (Supporting Information Table S23).

- Models: `best_none` = CMoNet (Mean), `--fusion_type none`, parameters from `params_tuned/tune_T1_none_f{k}.json`;
  `abl_graphonly` = Graph only, `--fusion_type gate --no_grid --no_volume`, parameters from
  `params_tuned/tune_T4_nogrid_f{k}.json`. Seeds 22, 32 and 42.
- `params/{name}_lnysc_fold{k}.json`: the tuned parameters unchanged; the class counts (`n_strong`, `n_weak`) are
  recomputed on the Ln/Y/Sc-free training set.
- Folds: `data/splits/split_lnysc/split_fold{k}.json`; grid normalisation: `data/norm_stats/norm_lnysc/lnysc_fold{k}.json`.
- Runs: `results/runs/regression/lnysc_removed/{name}_lnysc_f{k}_s{seed}`.

These runs are compared with the grouped-CV runs evaluated with the Ln/Y/Sc structures removed from the test set only
(identical test sets; Nadeau-Bengio corrected t test on the split-wise seed means). Results: `analysis/generalization/oms_lnysc/`.
