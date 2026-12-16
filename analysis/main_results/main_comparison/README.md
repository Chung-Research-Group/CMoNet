# main_comparison

**Paper:** Tables 1, 2, S12 (model rows), S13, Figures 2, 3, 4, S5, S6, S8

All models on the five grouped splits (three seeds each), and the comparison of the grouped with the ungrouped splits.

Files:
- `per_run.csv`: metrics of every run of the grouped splits (per MOF)
- `summary.csv`: mean and standard deviation (SD) over the five split averages
- `paired_tests.csv`: pairwise comparisons per metric: split averages of models A and B, difference, splits in which A
  is higher, corrected t-test (`p_t_fold`, interval `nb_ci_*`), bootstrap intervals (`fc_ci_*`: over splits and MOFs;
  `ci_*`, `p_boot`: pooled predictions), McNemar test on the pooled predictions
- `pred_hydrophilic_fraction.csv`: lowest and highest share of test MOFs predicted hydrophilic among the three runs of a
  split (Table S13)
- `confusion_counts.csv`: confusion matrices of the three-run ensembles over all test MOFs (Figures S5, S6)
- `common_set_runs.csv`, `common_set_summary.csv`, `common_set_paired.csv`: the same on the MOFs that every model can
  process
- `ungrouped/`: metrics per run and summaries under the ungrouped splits, per MOF (`material_*`) and per structure
  (`structure_*`), on all MOFs and on the common set (Figure S8)
- `ungrouped_vs_grouped.csv`, `ungrouped_vs_grouped_summary_*.csv`: change from the grouped to the ungrouped split
  (Figure 4, Section 3.4)
- `leakage_material.json`: ROC-AUC (area under the receiver operating characteristic curve) of the test MOFs with and without duplicates in training under both splits (Figure 4)
- `tables/`: Tables 1, 2, S12 and S13 as computed (`table1_2_numeric.csv` = mean and SD of Tables 1 and 2;
  `table_s12_formatted.csv` = Table S12 in the layout of the paper)

Code: `compare_models.py`.
