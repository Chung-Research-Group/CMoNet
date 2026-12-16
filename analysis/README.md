# analysis

Analyses behind the numbers of the paper, grouped by topic. Each folder has a README naming the table, figure or
statement it supports, what was computed, its files and its code. `paper/build.sh` rebuilds the paper's figures and
tables from these outputs.

| Folder | Analyses (paper item) |
|---|---|
| `main_results/` | `predictions` (test predictions of all runs), `main_comparison` (Tables 1, 2, S12, S13; Figures 2–4, S5, S6, S8), `summary_tables` (Tables S16, S17, S22, S23), `descriptor_rf` (Table 1), `moformer_subset`, `moformer_unhandled_units`, `model_size` (Section 3.2) |
| `model_choices/` | `pooling_selection` (Table S3), `hyperparameter_tuning` (Tables S5, S7, S10, S11, S15), `classification_vs_regression` (Table S6), `clipping` (Section 3.1), `mask_grid` (Table S12), `operating_point` (Table S14) |
| `data_and_evaluation/` | `reference_pressure` (Section 2.1), `gemc_flags` (Figure S1), `ewald_convergence` (Table S2), `evaluation_units` (Table S4), `mixed_label_groups` (Table S9) |
| `leakage_and_duplicates/` | `leakage` (Figure 4, Table S18), `duplicate_label_effects`, `shared_metal_linker` (Table S19) |
| `generalization/` | `time_split_sizes`, `time_split_control` (Table S22), `oms_lnysc` (Table S23) |
| `screening/` | `prefilter_gas`, `prefilter_cost` (Table S20), `timing` (Table S21) |

`bash analysis/run_all.sh` reruns all analyses from the stored runs (CPU, about 20 minutes); `--with-release` adds the
steps that need the large files of the GitHub release. `common.py` holds the shared paths, loaders, metrics and tests.

Conventions used throughout:
- **MOF** (evaluation unit, called `material` or `unit` in the files): a (duplicate group, label) pair of test
  structures. The predicted log<sub>10</sub> K<sub>H</sub> is averaged over its structures; the MOF is classified as
  hydrophilic when this mean is −3 or higher, and the mean is the score for the ROC-AUC (area under the receiver operating characteristic
  curve).
- Metrics are computed per run, averaged over the three seeds (22, 32, 42) of a split ("split average"), and reported as
  mean (standard deviation, SD) over the five grouped splits.
- Column abbreviations: `auc` ROC-AUC, `acc` accuracy, `f1w` weighted F1-score, `mcc` Matthews correlation coefficient,
  `rec1` / `rec0` recall of the hydrophilic / hydrophobic class, `fold` = split − 1.
- Pairwise tests: `nb_*` = corrected resampled t-test over the five split averages (Nadeau and Bengio), `boot_*` /
  `ci*` = bootstrap 95% interval (hierarchical over splits and MOFs unless the README says otherwise).
- Test predictions of every run are in `main_results/predictions/` and in `results/runs/`.
