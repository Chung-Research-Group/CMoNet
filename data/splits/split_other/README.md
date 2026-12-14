# Ungrouped and deposition-year splits of the 2,674 structures

As for `split_v2keep_cn`, the 2,609 structures of the original data set keep their assignment, and the 65 added
structures are placed by the rule of each split.

| split | rule for the 65 added structures | result (train / val / test, hydrophilic share) |
|---|---|---|
| ungrouped (Figure 4), `ungrouped/split_fold{k}.json` | random, stratified by label (seed 42): test folds dealt round-robin from the fold with the fewest structures of that class; validation share nearest to 1/8 (`added65_ungrouped.csv`) | per fold 1,871–1,872 / 267–268 / 534–536, share 0.268–0.270 |
| deposition year, `time/split_time.json` | by CrystalNets group (`data/groups/groups_2676`) (`added65_time.csv`) | 1,771 / 251 / 591, 61 excluded; share 0.258 / 0.259 / 0.301 |

The charge-control runs use the grouped folds (`../split_v2keep_cn/cv5_folds`).

The time split rule:
- The group year is the earliest known year (from the CoRE ID) in the CrystalNets group ('0000' = unknown).
- Groups whose years are all unknown are excluded.
- Group year < 2019 goes to train and val; ≥ 2019 goes to test.

How the 65 added structures were placed (`added65_time.csv`):
- 48: own group year < 2019, so train (44) or val (5). The validation count keeps the class share of the validation set nearest to the original one.
- 12: own group year ≥ 2019, so test.
- 3: own group year unknown, so excluded.
- 1: `2013[Ni][xmz]3[ASR]5` belongs to an existing group and follows that group (train).
- **1 excluded: `2017[Zn][sql]3[ASR]2`**.
  - It belongs to CrystalNets group 363, whose group year is 2024, so that group is in test.
  - Its own year is 2017. By the group definition it would make the group year 2017, which means it cannot be in test.
  - Moving the group to train would change the original assignment.
  - It is therefore excluded from the time split, the same treatment as the structures with unknown year.
  - It stays in every other split (group cv5, ungrouped, 8:1:1).

No CrystalNets group has members in both train/val and test of the time split.
