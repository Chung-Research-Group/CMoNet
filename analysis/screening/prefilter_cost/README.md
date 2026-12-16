# prefilter_cost

**Paper:** Table S20 (Widom insertion time of the discarded MOFs), Section 3.5

Share of the Widom insertion time that the screening of Table S20 would save. Each test MOF is weighted by the median
time to a relative error of 10% of the 30 structures of Table S21 in its log<sub>10</sub> K<sub>H</sub> bin.

Files:
- `bin_median_time.csv`: median time (s) and number of the 30 structures in each log<sub>10</sub> K<sub>H</sub> bin
- `spearman_widom_vs_logKH.csv`: Spearman correlation between this time and log<sub>10</sub> K<sub>H</sub>
- `prefilter_time_weighted_per_run.csv`: share of the test MOFs discarded and share of their time, per run and target
  hydrophobic recall
- `prefilter_time_weighted_summary.csv`: mean and standard deviation (SD) over the five splits (seed means per split)

Code: `prefilter_cost.py`.
