# classification_vs_regression

**Paper:** Table S6, Section 3.1

Every model was also trained as a binary classifier (hydrophilic or hydrophobic) on the same five grouped splits, tuned
again for this target, and compared with the regression models of the paper on the same test MOFs. Settings of the
classifier runs: `configs/classification_vs_regression/`; runs: `results/runs/classification_vs_regression/`. Two cases
were tuned again (`configs/classification_vs_regression/followup_params/`): CMoNet (Gate) in splits 3 and 4, whose best
trial lay at a bound of the search range (the range was extended and the result used because its validation ROC-AUC
was higher, as for the regression models in `analysis/hyperparameter_tuning`), and CGCNN in splits 3 and 5, whose
first study ended with fewer than 100 completed trials because most trials ran out of GPU memory.

Files:
- `table_s6.csv`: ROC-AUC of each model as classifier and by regression, mean (SD) over the five split averages; the
  difference with the number of splits in which regression is higher, the p-value of the corrected resampled t-test,
  and the hierarchical bootstrap 95% interval (`ci95`; `nb_ci95` = interval of the corrected t-test)
- `other_metrics.csv`: the same for accuracy, MCC and hydrophilic recall
- `per_split.csv`: metrics of both versions per split (mean over the three seeds)
- `per_run.csv`: metrics of every run (`task`: `cls` = classifier, `reg` = regression)

Code: `compare.py`.
