# Grouped 5-fold split without Ln, Y and Sc structures (Table S23)

`split_fold{k}.json` is the grouped fold k (`../split_group/cv5_folds/split_fold{k}.json`) with every structure that
contains a lanthanide, Y or Sc removed from the training, validation and test sets (281 of the 2,674 structures, 131 of
them hydrophilic; list in `lnysc_structures_2674.txt`). Ln/Y/Sc structure: the `Metal Types` column of
`data/filtered/dataset/ASR_data_without_error_unlabeled.csv` contains one of La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc.

| fold | train | val | test | removed (train/val/test) | hydrophilic (train/val/test) |
|---|---|---|---|---|---|
| 0 | 1,659 | 248 | 486 | 214 / 18 / 49 | 412 / 62 / 114 |
| 1 | 1,679 | 237 | 477 | 194 / 30 / 57 | 418 / 53 / 117 |
| 2 | 1,669 | 227 | 497 | 203 / 39 / 39 | 421 / 44 / 123 |
| 3 | 1,700 | 251 | 442 | 173 / 15 / 93 | 409 / 64 / 115 |
| 4 | 1,673 | 229 | 491 | 200 / 38 / 43 | 418 / 51 / 119 |

The same numbers are in `summary.json`. Grid statistics of each fold: `data/norm_stats/norm_lnysc/`.
