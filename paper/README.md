# Paper tables and figures

`bash paper/build.sh` rebuilds every figure and table of the paper from `analysis/` and `data/` (CPU, a few minutes):

- `figures/`: Figures 1–4, Scheme 1, table-of-contents (TOC) graphic, Figures S1–S8 (PDF and PNG); `figure_data/<figure>/`: their inputs
- `tables/`: Tables 1, 2, S10–S13, S15 (`.csv`), `hyperparameter_sources.csv` (source file of each value of Tables S10,
  S11, S15), `dataset_numbers.csv` (data-set numbers of Section 2.1)

Code: `scripts/` (build steps and tables), `figure_scripts/` (one script per figure), `training/` (training and tuning
scripts of the paper's runs). `_cache/` keeps the UMAP (uniform manifold approximation and projection) coordinates of Figure 1 and the IRMOF-1 grid.

Where each item comes from (folders under `analysis/` unless another path is given; each has a README naming its code):

| Item | Content | Source |
|---|---|---|
| Table 1 | Classification performance (ROC-AUC: area under the receiver operating characteristic curve) on the test sets | `main_results/main_comparison`, `descriptor_rf`, `moformer_subset` |
| Table 2 | CMoNet (GCCA, graph-conditioned cross-attention) and its ablation variants | `main_results/main_comparison` |
| Figure 1 | Data set: log<sub>10</sub> K<sub>H</sub>, duplicate groups, UMAP of pore descriptors | `data/` |
| Scheme 1, TOC | Architecture of CMoNet, shown for IRMOF-1 | `paper/scripts/make_irmof1_grid.py` |
| Figures 2, 3 | Pooling strategies and benchmarks; screening curves; input contributions | `main_results/main_comparison`, `predictions` |
| Figure 4 | Leakage between duplicate structures | `leakage_and_duplicates/leakage` |
| Table S1 | Structure checks | `data/filtered/dataset/filter_log.txt` (`scripts/dataset/step2_filter.py`) |
| Table S2 | Convergence of the real-space Ewald sum | `data_and_evaluation/ewald_convergence` |
| Table S3 | Selection of the pooling strategy | `model_choices/pooling_selection` |
| Table S4 | Three evaluation units | `data_and_evaluation/evaluation_units` |
| Tables S5, S7 | Search spaces of CMoNet and CGCNN (crystal graph convolutional neural network) | `model_choices/hyperparameter_tuning` |
| Table S6 | Classifiers against regression | `model_choices/classification_vs_regression` |
| Table S8 | Fine-tuning settings of MOFormer and PMTransformer | `benchmarks/wrappers/` |
| Figure S1 | Class composition of the folds | `data/splits/split_group` |
| Figure S2 | ROC curves; errors by distance from the threshold | `main_results/predictions` |
| Table S9 | Groups with both labels removed | `data_and_evaluation/mixed_label_groups` |
| Figures S3, S4 | Pore descriptors, metals, topologies of the two classes | `data/` |
| Tables S10, S11, S15 | Optimal hyperparameters | `configs/regression/` |
| Table S12 | Pairwise comparisons | `main_results/main_comparison`, `model_choices/mask_grid` |
| Table S13 | Each model in each split | `main_results/main_comparison` |
| Table S14 | Threshold-independent metrics | `model_choices/operating_point` |
| Figures S5, S6, S8 | Confusion matrices; grouped against ungrouped splits | `main_results/main_comparison` |
| Tables S16, S17 | Ablations with mean pooling; Graph only with other charges | `main_results/summary_tables` |
| Figure S7 | Electrostatic grid of IRMOF-1 | `paper/scripts/make_irmof1_grid.py` |
| Table S18 | ROC-AUC change under the ungrouped split | `leakage_and_duplicates/leakage` |
| Table S19 | MOFs with duplicates or shared metal and linker | `leakage_and_duplicates/duplicate_label_effects`, `shared_metal_linker` |
| Table S20 | Simulations saved in a screening | `screening/prefilter_gas`, `prefilter_cost` |
| Table S21 | Computing time per structure | `screening/timing` |
| Table S22 | Split by deposition year | `main_results/summary_tables`, `generalization/time_split_control`, `time_split_sizes` |
| Table S23 | Open metal sites; removing Ln, Y and Sc | `main_results/summary_tables`, `generalization/oms_lnysc` |

Numbers in the text: `data_and_evaluation/reference_pressure`, `gemc_flags`; `model_choices/clipping`;
`main_results/model_size`, `moformer_unhandled_units`.

The figures were laid out with these scripts; fonts and colours of the published versions may differ slightly.
