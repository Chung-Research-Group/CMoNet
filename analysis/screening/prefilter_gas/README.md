# prefilter_gas

**Paper:** Table S20, Section 3.5

Screening for gas separation under humid conditions with CMoNet (GCCA, graph-conditioned cross-attention): MOFs with a predicted log<sub>10</sub>
K<sub>H</sub> above a threshold are discarded without simulation. The threshold is chosen on the validation set of each
run for a target hydrophobic recall (90% or 95%) and applied to its test set. A second rule with a reject option assigns
MOFs below a lower and above an upper threshold automatically (both chosen on the validation set for a precision of
0.95) and leaves the rest for simulation. The validation predictions were computed from the saved weights of each run
(`val_predictions/`, with the test predictions of the same models).

Files:
- `recall_target_per_run.csv`, `recall_target_summary.csv`: threshold, hydrophobic recall on the test set, share of test
  MOFs discarded, share of hydrophilic MOFs among them
- `normal_approx.json`: share discarded expected from an equal-variance binormal receiver operating characteristic (ROC) curve with the mean test
  ROC-AUC (area under that curve) and
  the hydrophilic fraction
- `three_way_per_run.csv`, `three_way_summary.csv`: the rule with a reject option
- `reject_option_no_threshold.csv`: runs in which no upper threshold reached a precision of 0.95 (`t_hi_inf`)
- `val_predictions/`: validation and test predictions of the 15 runs

Code: `repredict_val.py` (validation predictions; inputs of the release), `prefilter.py`.
