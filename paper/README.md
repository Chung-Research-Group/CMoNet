# Paper tables and figures

Each table and figure of the paper and where its numbers come from. Each folder in `analysis/` holds the outputs of one
analysis, with a README that names the table, figure, or sentence it supports. Run the build scripts from the
repository root (`bash paper/build_all.sh`, `bash paper/build_final_figures.sh`; CPU only).

| Item | Content | Made by | Output or data |
|---|---|---|---|
| Table 1 | Classification performance on the test sets | analysis/main_comparison, analysis/descriptor_rf, analysis/moformer_subset | paper/tables/Table1.csv |
| Table 2 | Classification performance of CMoNet (GCCA) and its ablation variants | analysis/main_comparison | paper/tables/Table2.csv |
| Figure 1 | The dataset | paper/final_figures/scripts/make_fig1.py | paper/final_figures/figure_data |
| Scheme 1 | Architecture of CMoNet, shown for IRMOF-1 | paper/final_figures/scripts/make_scheme.py, cmonet_art.py | IRMOF-1 grid (paper/_cache) |
| Figure 2 | Comparison of CMoNet (GCCA) with the other pooling strategies and the benchmark models | paper/final_figures/scripts/make_figs23.py, prefilter_curves.py | paper/final_figures/figure_data/Figure2_3 |
| Figure 3 | Contributions of the inputs of CMoNet (GCCA) | paper/final_figures/scripts/make_figs23.py | paper/final_figures/figure_data/Figure2_3 |
| Figure 4 | Leakage between duplicate structures | paper/final_figures/scripts/make_fig4.py; analysis/leakage | paper/final_figures/figure_data/Figure4 |
| TOC | Table of contents graphic | paper/final_figures/scripts/make_toc.py, cmonet_art.py | IRMOF-1 grid (paper/_cache) |
| Table S1 | Criteria used to identify CR structures and the number of structures removed by each method | analysis/dataset_numbers, data/filtered/dataset/filter_log.txt | data/structures.csv |
| Table S2 | Convergence of the Ewald real space sum | analysis/ewald_convergence |  |
| Table S3 | Selection of the pooling strategy | analysis/pooling_selection |  |
| Table S4 | Evaluation units | analysis/evaluation_units |  |
| Table S5 | Hyperparameter search space for CMoNet | search space in paper/training/tune_paper.py; analysis/hyperparameter_tuning |  |
| Table S6 | Classification versus regression on log10 KH | analysis/classification_vs_regression |  |
| Table S7 | Hyperparameter search space for CGCNN | search space in benchmarks/wrappers (CGCNN tuning) |  |
| Table S8 | Fine-tuning settings of the pretrained benchmark models | benchmarks/wrappers |  |
| Figure S1 | Class composition of the cross-validation folds by structure and by MOF | paper/figure_scripts/make_si.py |  |
| Figure S2 | ROC curves and misclassification by distance from the threshold | paper/figure_scripts/make_si.py; analysis/operating_point |  |
| Table S9 | Exclusion of groups with both labels | analysis/mixed_label_groups |  |
| Figure S3 | Distributions of textural properties for hydrophobic and hydrophilic MOFs | paper/figure_scripts/make_si.py |  |
| Figure S4 | Metals and topologies of hydrophobic and hydrophilic MOFs | paper/figure_scripts/make_si.py |  |
| Table S10 | Optimal hyperparameters of CMoNet in each split | paper/scripts/make_tables.py | configs/ (output paper/tables/TableS4.csv) |
| Table S11 | Optimal hyperparameters of CGCNN in each split | paper/scripts/make_tables.py | configs/ (output paper/tables/TableS5.csv) |
| Table S12 | Pairwise statistical comparisons between models | analysis/main_comparison; analysis/mask_grid (mask-grid rows) | output paper/tables/TableS6.csv; recomputed values paper/final_figures/figure_data/TableS12_recomputed.csv |
| Table S13 | ROC-AUC, accuracy, and percentage of MOFs predicted as hydrophilic for each model in each split | paper/scripts/make_tables.py; analysis/mask_grid (mask-grid rows) | output paper/tables/TableS7.csv |
| Table S14 | Threshold-independent metrics | analysis/operating_point |  |
| Figure S5 | Confusion matrices of the pooling strategies and benchmark models | paper/figure_scripts/make_si.py |  |
| Table S15 | Optimal hyperparameters of the separately tuned ablation variants | paper/scripts/make_tables.py | configs/ (output paper/tables/TableS8.csv) |
| Figure S6 | Confusion matrices of the ablation variants | paper/figure_scripts/make_si.py |  |
| Table S16 | Ablations of the inputs with mean pooling | analysis/summary_tables |  |
| Table S17 | Graph only with alternative charges | analysis/summary_tables |  |
| Figure S7 | Electrostatic grid of IRMOF-1 | paper/figure_scripts/make_si.py, paper/scripts/make_irmof1_grid.py |  |
| Table S18 | Computing time per structure | analysis/timing |  |
| Figure S8 | Accuracy, weighted F1-score, and ROC-AUC under grouped and ungrouped splits | paper/figure_scripts/make_si.py; analysis/leakage |  |
| Table S19 | Confidence intervals of the leakage analysis | analysis/leakage |  |
| Table S20 | Predictions for MOFs with duplicates of opposite label and for MOFs sharing metal and linker | analysis/duplicate_label_effects, analysis/shared_metal_linker |  |
| Table S21 | Simulations saved by prescreening | analysis/prefilter_gas, analysis/prefilter_water, analysis/prefilter_cost |  |
| Table S22 | Split by deposition year | analysis/summary_tables, analysis/time_split_control, analysis/time_split_sizes, analysis/time_split_and_oms_counts |  |
| Table S23 | Training with MOFs with OMS and without Ln, Y, and Sc | analysis/summary_tables, analysis/oms_lnysc, analysis/time_split_and_oms_counts |  |

## Notes

- `paper/build_all.sh` remakes the SI figures, the tables in `paper/tables/` and the dataset numbers from `analysis/`.
  `paper/build_final_figures.sh` remakes Figures 1–4, Scheme 1, and the TOC graphic.
- The files in `paper/tables/` are named as written by `make_tables.py`: `TableS4` = Table S10, `TableS5` = Table S11,
  `TableS6` = Table S12, `TableS7` = Table S13, `TableS8` = Table S15.
- The figures of the submitted manuscript were restyled (fonts and colors), and Scheme 1a and the TOC graphic were
  rendered separately; the scripts here reproduce their content and data, not their final styling.
- `paper/tables/Table1.csv` holds the values of the submitted manuscript. Rebuilding it from the stored random-forest
  runs gives slightly different Descriptor RF values (accuracy 0.73, MCC 0.39, recall 0.51) and adds the two
  "Descriptor RF + charge statistics" rows; the ROC-AUC (0.79) is the same.
