# Data set including structures with open metal sites (OMS)

5,132 structures = the 4,906 structures of the earlier OMS data set − 2 removed + 228 added (163 with OMS and the 65
added structures without OMS). Used for the runs with OMS structures (SI Table S23).

| File | Content |
|---|---|
| `labels_withOMS_5132.csv` | `mof_id,label` for the 5,132 structures (1,755 hydrophilic, 0.342) |
| `labels_withOMS_reg_5126.csv` | the same without the 6 structures that lack K<sub>H</sub> (regression runs) |
| `target_withOMS.csv` | `coreid,K_H(mmol/g) Pa)` for 5,126 structures; label = 1 exactly when log<sub>10</sub> K<sub>H</sub> > −3 |
| `target_missing_KH.csv` | the 6 OMS structures without a finite K<sub>H</sub> in CoRE MOF 2024 (2 not listed, 4 NaN); their labels come from the K<sub>H</sub> classes of the source table, so they are used for classification only |
| `grids_stats.csv`, `grids_failed.csv` | grid generation of the 163 new OMS structures (0 failures) |

Checks made when the data set was assembled:
- All 228 added CIFs carry PACMAN charges (one finite `_atom_site_charge` per atom; |net charge| per cell ≤ 1.3e-8 e).
- Graphs and grids were built with the default settings of `cmonet/features/` (0.5 Å spacing, probe 1.4 Å), the same
  as for the other structures; rebuilding 5 structures gave identical arrays.
- Duplicate groups: `data/groups/groups_withOMS/split_assignment_new.csv` (CrystalNets; the earlier groups are unchanged).
- Splits: `data/splits/split_withOMS_cn/cv5_folds/` (the 4,904 kept structures keep their folds; the 228 added follow
  their CrystalNets group or are placed class-balanced, seed 42). No group crosses train, validation and test.
  Per fold: train 3,592–3,595, validation 512, test 1,025–1,028; hydrophilic share 0.341–0.343 in every set.
- Grid normalisation: `data/norm_stats/` (training structures of each fold).
