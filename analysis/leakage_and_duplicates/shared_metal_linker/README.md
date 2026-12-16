# shared_metal_linker

**Paper:** Table S19 (bottom)

ROC-AUC (area under the receiver operating characteristic curve) under the grouped splits of the test MOFs whose metal and linker occur in the training set with another net,
and of the other test MOFs, with the bootstrap 95% interval of the difference.

Files:
- `auc.csv`: per model: number of MOFs, ROC-AUC with and without a shared metal and linker, difference and interval
- `material_flags.csv`: one row per test MOF and split: whether it shares metal and linker with the training
  (`with_train`) or the training and validation set (`with_trainval`)

Code: `shared_metal_linker.py`.
