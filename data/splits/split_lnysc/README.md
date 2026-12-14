# Grouped 5-fold split without Ln, Y and Sc structures

- **Ln/Y/Sc structure**: the `Metal Types` column of `data/dataset_v3/dataset/ASR_data_without_error_unlabeled.csv`
  contains one of La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc (the same element set as the Ln/Y/Sc flag of the
  descriptor random forest).
- **Folds**: `split_fold{k}.json` is grouped fold k (`../split_v2keep_cn/cv5_folds/split_fold{k}.json`) with every
  Ln/Y/Sc structure removed from train, validation and test. Nothing else is changed, so the test set equals the
  grouped-CV test set minus Ln/Y/Sc structures.

## Counts
- Ln/Y/Sc among the 2,674 structures: **281** (131 hydrophilic).
  - 276 belong to the 2,609 structures of the original data set.
  - 5 come from the 65 added structures: 2015[Eu][nan]3[ASR]3, 2015[Tb][nan]3[ASR]4, 2016[Eu][nan]3[ASR]5,
    2016[Yb][lcy]3[ASR]1 and 2018[Eu][nan]3[ASR]1.
  - The full list is in `lnysc_structures_2674.txt`.

| fold | train | val | test | removed (train/val/test) | hydrophilic (train/val/test) |
|---|---|---|---|---|---|
| 0 | 1,659 | 248 | 486 | 214 / 18 / 49 | 412 / 62 / 114 |
| 1 | 1,679 | 237 | 477 | 194 / 30 / 57 | 418 / 53 / 117 |
| 2 | 1,669 | 227 | 497 | 203 / 39 / 39 | 421 / 44 / 123 |
| 3 | 1,700 | 251 | 442 | 173 / 15 / 93 | 409 / 64 / 115 |
| 4 | 1,673 | 229 | 491 | 200 / 38 / 43 | 418 / 51 / 119 |

Each fold holds 2,393 = 2,674 − 281 structures. The same numbers are in `summary.json`.

## Grid normalisation
`data/norm_stats/norm_lnysc/lnysc_fold{k}.json`: statistics over the training structures of each fold
(`cmonet/compute_norm_stats.py`).
