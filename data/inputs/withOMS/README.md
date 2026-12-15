# Data set including structures with open metal sites (OMS)

The 5,132 labeled structures that passed the structure checks, including the 2,458 with open metal sites (Table S23).
Graphs and grids of the OMS structures are on the GitHub release (`bash download_data.sh --only inputs`); they were
made with the same settings as for the other structures.

| File | Content |
|---|---|
| `labels_withOMS_5132.csv` | `mof_id,label` for the 5,132 structures (1,755 hydrophilic, 0.342) |
| `labels_withOMS_reg_5126.csv` | the same without the 6 structures that have no finite K<sub>H</sub> (regression runs) |
| `target_withOMS.csv` | `coreid,K_H(mmol/g) Pa)` for the 5,126 structures; label = 1 exactly when log<sub>10</sub> K<sub>H</sub> > −3 |
| `target_missing_KH.csv` | the 6 OMS structures without a finite K<sub>H</sub> in the CoRE MOF 2024 water data; their labels come from the K<sub>H</sub> classes of the database, so they are used only by the classifiers |

Duplicate groups: `data/groups/withOMS/groups.csv`; splits: `data/splits/split_withOMS/` (no group crosses training,
validation and test; per fold training 3,592–3,595, validation 512, test 1,025–1,028 structures, hydrophilic share
0.341–0.343 in every set); grid statistics: `data/norm_stats/norm_withOMS*/`.
