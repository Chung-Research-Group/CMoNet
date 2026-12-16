# hyperparameter_tuning

**Paper:** Section 2.4, Tables S5, S7, S10, S11, S15

Optuna studies of CMoNet (T1 Mean, T2 GCCA (graph-conditioned cross-attention), T3 Gate, T4 w/o grid, T5 w/o graph, T6 Mean w/o charge, T7 Graph only
w/o charge, T8 GCCA w/o charge) and CGCNN (C; crystal graph convolutional neural network), one study per split (`_f0` to `_f4`), each with 100 completed trials.
Trials that ran out of GPU memory were repeated with gradient accumulation (2, 4 or 8 micro batches of 128, 64 or 32
structures; `paper/training/oom_handling.py`); the BatchNorm layers of the graph encoders then see micro-batch statistics.
When the optimum of a continuous hyperparameter lay within 5% of the end of its range on the logarithmic scale, the
range was extended by a factor of ten in that direction and 50 further trials were run; the extended result was used
only if its validation ROC-AUC (area under the receiver operating characteristic curve) was higher. The test sets are not used.

Files:
- `tuning_summary.csv`: per study: completed and out-of-memory trials, trials with gradient accumulation, best
  validation ROC-AUC, the bound the best trial lay at (`none` if inside the range), best validation ROC-AUC of the
  extended search, the selected value and where it comes from (`source`: study database and trial number; the study
  databases are in the GitHub release, `bash download_data.sh --only tuning`)
- `micro_batch_counts.csv`: completed trials per micro-batch size, for each study and extended search

The selected parameters are in `configs/regression/params_tuned/`.

Code: `tuning_summary.py` (reads the study databases of the release).
