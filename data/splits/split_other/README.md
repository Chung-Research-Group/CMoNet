# Stage B splits other than split_v2keep_cn (instruction 20; script `../code/b9_splits_other.py`)

Principle (same as split_v2keep_cn):
- The 2,609 common structures keep their paper assignment.
- The 65 added structures are placed by each split's own rule.
- The 2 structures removed in v3 are dropped.

| split | source | added 65 | result (train / val / test, hydrophilic share) |
|---|---|---|---|
| charge control (R48) | paper R48 used the group cv5 folds | — | use `../split_v2keep_cn/cv5_folds` (no new split) |
| ungrouped (Figure 4) | `MEFNet_package/data/splits/ungrouped/split_fold{k}.json` (random StratifiedKFold; 1/8 of the rest as val) | random, stratified by label (rng 42): test folds dealt round-robin from the fold with the fewest structures of that class; val share nearest to 1/8 | per fold 1,871–1,872 / 267–268 / 534–536, share 0.268–0.270 (paper 1,827 / 261 / 523) |
| time (R49) | `revision/R49_time_split/splits/time_assignment.csv` | by the stage B CrystalNets group (`../grouping_cn/groups_2676`) | 1,771 / 251 / 591, 61 excluded; share 0.258 / 0.259 / 0.301 (paper 1,727 / 246 / 581, 57 excluded) |

The time split rule:
- The group year is the earliest known coreid year of the CrystalNets group ('0000' = unknown).
- Groups whose years are all unknown are excluded.
- Group year < 2019 goes to train and val; ≥ 2019 goes to test.

How the 65 added structures were placed (`added65_time.csv`):
- 48: own group year < 2019, so train (44) or val (5). The val count keeps the class val share nearest to the paper's.
- 12: own group year ≥ 2019, so test.
- 3: own group year unknown, so excluded.
- 1: `2013[Ni][xmz]3[ASR]5` belongs to a paper group and follows that group (train).
- **1 excluded: `2017[Zn][sql]3[ASR]2`** (instruction 20 supplement).
  - It belongs to the paper CrystalNets group 363, whose group year is 2024, so that group is in test.
  - Its own year is 2017. By the group definition it would make the group year 2017, which means it cannot be in test.
  - Moving the group to train would change the paper assignment.
  - It is therefore excluded from the time split, the same treatment as the structures with unknown year.
  - It stays in every other split (group cv5, ungrouped, 8:1:1).

No CrystalNets group has members in both train/val and test of the time split.
