# Stage B Ln/Y/Sc-free cv5 folds (R33 2-2b)

Made by `revision/stageB/code/make_split_lnysc_B.py` (2026-11-27). Same rule as the v3 folds
`revision/R33_oms/lnysc/` (made by `revision/code/instr8_prep.py`, instruction 8).

## Rule
- **Ln/Y/Sc structure**: the `Metal Types` column contains one of La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc.
  - This is the same column and element set as the PI descriptor baseline `M_LnYSc` flag.
  - Source table: the v3 bundle CoRE ASR table
    `stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv`.
    v3 used `MEFNet_package/data/dataset/fig1_data.csv`. The two tables are identical in `Metal Types` on the 2,609 common structures.
- **Folds**: `split_fold{k}.json` is the stage B group cv5 fold k (`split_v2keep_cn/cv5_folds/split_fold{k}.json`) with
  every Ln/Y/Sc structure removed from **train, val and test**.
  - This follows the v3 rule. The test set therefore equals the 2-2a test set: the stage B base-fold test minus Ln/Y/Sc.
  - Nothing else is changed. The CrystalNets groups are `grouping_cn/groups_2676`.

## Counts
- Ln/Y/Sc among the 2,674 structures: **281** (131 hydrophilic).
  - 276 are common structures. This is identical to the v3 `lnysc_structures.txt` restricted to the common structures; every one of its 276 entries is in the 2,674.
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
`stageB_input/norm_lnysc/lnysc_fold{k}.json` was made with `stageB_input/code/compute_norm_stats_B.py`:
- `--grid_dir stageB_input/grids_v3_all`, with the statistics taken over the train structures of each fold.
- Command log: `norm_lnysc/run.log`.
