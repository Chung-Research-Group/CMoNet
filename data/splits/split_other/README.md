# Ungrouped and deposition-year splits of the 2,674 structures

| Split | Files | Sets (training / validation / test, hydrophilic share) |
|---|---|---|
| Ungrouped 5-fold split (Figure 4, Figure S8): duplicate structures are not grouped; stratified by label | `ungrouped/split_fold{k}.json` | per fold 1,871–1,872 / 267–268 / 534–536, share 0.268–0.270 |
| Deposition-year split (Table S22) | `time/split_time.json`, `time/time_assignment.csv` | 1,771 / 251 / 591; 61 structures excluded; share 0.258 / 0.259 / 0.301 |

Deposition-year split:
- The year of a structure is the year in its CoRE ID (`0000` = unknown). The group year is the earliest known year
  among the structures of its duplicate group (`data/groups/groups.csv`).
- Groups with group year < 2019 form the training and validation sets, groups with group year ≥ 2019 the test set.
  No group has structures on both sides.
- Excluded (61): the 60 structures of groups whose years are all unknown, and `2017[Zn][sql]3[ASR]2`, a 2017 structure
  in a group whose other structures date from 2024 (counting it would move the whole group to the training side).

`summary.json`: number of structures and hydrophilic share of every set.
