# Paper tables and figures

`bash paper/build.sh` rebuilds every figure and table of the paper from the analysis outputs in `analysis/` and the data
in `data/` (CPU only, a few minutes). It writes:

- `figures/`: Figures 1–4, Scheme 1, the TOC graphic and Figures S1–S8 (PDF and PNG)
- `figure_data/<figure>/`: the input files of each figure
- `tables/`: Tables 1, 2, S10–S13 and S15 (`.csv`), `hyperparameter_sources.csv` (the configuration file of every value
  of Tables S10, S11 and S15) and `dataset_numbers.csv` (the numbers about the data set quoted in Section 2.1)

Scripts: `scripts/` (build steps, tables, data-set numbers, IRMOF-1 grid) and `figure_scripts/` (one script per figure).
`_cache/` holds the UMAP coordinates of Figure 1 and the IRMOF-1 grid, so that the build does not recompute them.
`training/` holds the training and tuning scripts used for the runs of the paper.
In the table, script paths are relative to `paper/` unless they start with `analysis/`, `benchmarks/` or `scripts/dataset/`
(relative to the repository).

| Item | Content | Script | Analysis or data |
|---|---|---|---|
| Table 1 | Classification performance on the test sets | `scripts/make_tables.py` | `analysis/main_comparison`, `analysis/descriptor_rf`, `analysis/moformer_subset` |
| Table 2 | CMoNet (GCCA) and its ablation variants | `scripts/make_tables.py` | `analysis/main_comparison` |
| Figure 1 | The data set: distribution of log<sub>10</sub> K<sub>H</sub>, agreement within duplicate groups, UMAP of the pore descriptors | `figure_scripts/make_fig1.py`, `umap_descriptors.py` | `data/` |
| Scheme 1 | Architecture of CMoNet, shown for IRMOF-1 | `figure_scripts/make_scheme.py`, `cmonet_art.py` | `scripts/make_irmof1_grid.py` |
| Figure 2 | CMoNet (GCCA) against the other pooling strategies and the benchmark models; screening curves | `figure_scripts/make_figs23.py`, `prefilter_curves.py` | `analysis/main_comparison`, `analysis/predictions` |
| Figure 3 | Contributions of the inputs of CMoNet (GCCA) | `figure_scripts/make_figs23.py` | `analysis/main_comparison` |
| Figure 4 | Leakage between duplicate structures | `figure_scripts/make_fig4.py` | `analysis/leakage`, `analysis/main_comparison` |
| TOC graphic | Table of contents graphic | `figure_scripts/make_toc.py` | `scripts/make_irmof1_grid.py` |
| Table S1 | Criteria of the structure checks and structures removed | `scripts/dataset/step2_filter.py` | `data/filtered/dataset/filter_log.txt` |
| Table S2 | Convergence of the real-space Ewald sum | `analysis/ewald_convergence/ewald_nmax.py`, `analyze.py` | `analysis/ewald_convergence` |
| Table S3 | Selection of the pooling strategy | `analysis/pooling_selection/pooling_selection.py` | `analysis/pooling_selection` |
| Table S4 | Three evaluation units | `analysis/evaluation_units/evaluation_units.py` | `analysis/evaluation_units` |
| Table S5 | Hyperparameter search space of CMoNet | `training/tune_paper.py` | `analysis/hyperparameter_tuning` |
| Table S6 | Classifiers against regression on log<sub>10</sub> K<sub>H</sub> | `analysis/classification_vs_regression/compare.py` | `analysis/classification_vs_regression` |
| Table S7 | Hyperparameter search space of CGCNN | `benchmarks/wrappers/tune_cgcnn_reg.py` | `analysis/hyperparameter_tuning` |
| Table S8 | Fine-tuning settings of MOFormer and PMTransformer | `benchmarks/wrappers/` | – |
| Figure S1 | Class composition of the folds | `figure_scripts/make_si.py` | `data/splits/split_group` |
| Figure S2 | ROC curves and misclassification by distance from the threshold | `figure_scripts/fig_roc_threshold.py` | `analysis/predictions` |
| Table S9 | Groups with both labels removed from the test sets | `analysis/mixed_label_groups/mixed_excluded.py` | `analysis/mixed_label_groups` |
| Figures S3, S4 | Pore descriptors, metals and topologies of the two classes | `figure_scripts/make_si.py` | `data/` |
| Tables S10, S11 | Optimal hyperparameters of CMoNet and CGCNN | `scripts/make_tables.py` | `configs/regression/` |
| Table S12 | Pairwise comparisons between models | `scripts/make_tables.py` | `analysis/main_comparison`, `analysis/mask_grid` |
| Table S13 | Results of each model in each split | `scripts/make_tables.py` | `analysis/main_comparison` |
| Table S14 | Threshold-independent metrics, recall at equal specificity | `analysis/operating_point/operating_point.py` | `analysis/operating_point` |
| Figures S5, S6 | Confusion matrices | `figure_scripts/make_si.py` | `analysis/main_comparison` |
| Table S15 | Optimal hyperparameters of the separately tuned ablation variants | `scripts/make_tables.py` | `configs/regression/` |
| Table S16 | Ablations with mean pooling | `analysis/summary_tables/make_summary_tables.py` | `analysis/summary_tables` |
| Table S17 | Graph only with other charges | `analysis/summary_tables/make_summary_tables.py` | `analysis/summary_tables` |
| Figure S7 | Electrostatic grid of IRMOF-1 | `figure_scripts/make_si.py`, `scripts/make_irmof1_grid.py` | – |
| Figure S8 | Grouped against ungrouped splits | `figure_scripts/make_si.py` | `analysis/main_comparison` |
| Table S18 | Change in ROC-AUC under the ungrouped split | `analysis/leakage/leakage.py` | `analysis/leakage` |
| Table S19 | MOFs with duplicates or with shared metal and linker | `analysis/duplicate_label_effects/duplicate_labels.py`, `analysis/shared_metal_linker/shared_metal_linker.py` | `analysis/duplicate_label_effects`, `analysis/shared_metal_linker` |
| Table S20 | Simulations saved in a screening for hydrophobic MOFs | `analysis/prefilter_gas/prefilter.py`, `analysis/prefilter_cost/prefilter_cost.py` | `analysis/prefilter_gas`, `analysis/prefilter_cost` |
| Table S21 | Computing time per structure | `analysis/timing/` (`time_steps.py`, `run_widom.py`, `summarize.py`) | `analysis/timing` |
| Table S22 | Split by deposition year | `analysis/summary_tables/make_summary_tables.py`, `analysis/time_split_control/analyze.py` | `analysis/summary_tables`, `analysis/time_split_control`, `analysis/time_split_sizes` |
| Table S23 | Training with open metal sites; removing Ln, Y and Sc | `analysis/summary_tables/make_summary_tables.py`, `analysis/oms_lnysc/lnysc.py` | `analysis/summary_tables`, `analysis/oms_lnysc` |

Numbers quoted in the text: data set (`tables/dataset_numbers.csv`), reference pressure of K<sub>H</sub>
(`analysis/reference_pressure`), clipped target (`analysis/clipping`), number of parameters (`analysis/model_size`),
structures marked by the database (`analysis/gemc_flags`), MOFs that MOFormer cannot process
(`analysis/moformer_unhandled_units`).

The figures of the paper were laid out with these scripts; their final fonts and colours may differ slightly.
