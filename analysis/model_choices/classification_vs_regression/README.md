# classification_vs_regression

**Paper:** Table S6, Section 3.1

Every model was also trained and tuned as a binary classifier (hydrophilic or hydrophobic) on the same five grouped
splits and compared with the regression models on the same test MOFs. Settings: `configs/classification_vs_regression/`;
runs: `results/runs/classification_vs_regression/`. Tuned again (`followup_params/` there): CMoNet (Gate) in splits 3
and 4 (best trial at a bound of the range; range extended as in `model_choices/hyperparameter_tuning`) and CGCNN (crystal graph convolutional neural network) in
splits 3 and 5 (fewer than 100 completed trials, most out of GPU memory).

Files:
- `table_s6.csv`: ROC-AUC (area under the receiver operating characteristic curve) of each model as classifier and by regression, mean (standard deviation, SD) over the five split averages; the
  difference with the number of splits in which regression is higher, the p-value of the corrected resampled t-test,
  and the hierarchical bootstrap 95% interval (`ci95`; `nb_ci95` = interval of the corrected t-test)
- `other_metrics.csv`: the same for accuracy, Matthews correlation coefficient (MCC) and hydrophilic recall
- `per_split.csv`: metrics of both versions per split (mean over the three seeds)
- `per_run.csv`: metrics of every run (`task`: `cls` = classifier, `reg` = regression)

Code: `compare.py`.
