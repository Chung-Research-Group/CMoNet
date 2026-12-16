# evaluation_units

**Paper:** Table S4, Section 2.4

ROC-AUC (area under the receiver operating characteristic curve) and accuracy evaluated at three levels: each structure, each MOF (duplicate group and label, as in the main
text), and each duplicate group with its majority label (groups with equal numbers of each label excluded).

Files:
- `table.csv`: Table S4 with all metrics, mean (standard deviation, SD) over the five splits
- `units.csv`: the same, numeric
- `per_run.csv`: metrics of every run at each level (`unit`)

Code: `evaluation_units.py`.
