# mixed_label_groups

**Paper:** Table S9, Section 3.1

Change in ROC-AUC (area under the receiver operating characteristic curve) when the 228 structures of the 33 groups with both labels are removed from the test sets (no model
retrained).

Files:
- `Table1_mixed_excluded.csv`, `Table2_mixed_excluded.csv`: Tables 1 and 2 without these groups, with the change in ROC-AUC
- `numeric.csv`: mean and standard deviation (SD) over the five splits, without these groups and with all MOFs (`*_full`)
- `per_run.csv`: metrics of every run (`set`: `full` or without the groups)

Code: `mixed_excluded.py`.
