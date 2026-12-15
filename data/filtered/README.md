# Final data set (2,674 structures without open metal sites)

Built from the CoRE MOF 2024 ASR structures with water Henry's constants. Compared with the earlier data set
(2,611 structures without open metal sites), **65 structures are added and 2 removed**: the MOFClassifier structure
check now uses scores computed directly on all 8,856 ASR CIF files instead of the scores listed in the database table.
2,674 structures form 2,023 MOFid groups (the CrystalNets groups used for the splits are in `data/groups/groups_2676`).

| Path | Content |
|---|---|
| `dataset/` | data set tables (`ASR_data_without_error*.csv`, `id_prop_{noOMS,withOMS}_{binary,quaternary}.csv`), filtering log (`filter_log.txt`, `filter_summary.csv`) and the direct MOFClassifier scores (`mofclassifier_direct_scores.csv`) |
| `lists/added_65.csv` | the 65 added structures: `coreid`, `cif_file`, `original_cif_name` (CoRE MOF 2024 CIF name = `refcode` column, e.g. `WIFGUP_ASR_pacman`), `common_name` (`name` column, `-` if none), `group_id`, label, `K_H_mmol_g_Pa`, `log10_KH`, split, test fold, MOFClassifier score, `mofid-v1`, `mofid-v2` |
| `lists/removed_2.csv` | the 2 removed structures, same columns; split values are those of the earlier data set |
| `mofid/mofid_noOMS.csv` | `mofid-v1`, `mofid-v2` of the 2,674 structures (MOFormer uses `mofid-v1`); `in_earlier_2611` = 1 for structures of the earlier data set |
| `splits/<noOMS,withOMS>/split_8_1_1/` | 8:1:1 MOFid-grouped split: `split_assignment.csv`, `split.json`, labels, `id_prop` files, log |
| `splits/noOMS/split_8_1_1/labels_logKH.csv` | `mof_id, log_KH` (log<sub>10</sub> of K<sub>H</sub> in mmol g⁻¹ Pa⁻¹) |
| `splits/<noOMS,withOMS>/cv5_folds/` | MOFid-grouped 5-fold split (seed 42, StratifiedGroupKFold; test 1/5, validation 1/8 of the rest) |
| `MANIFEST.tsv` | size and sha256 of every file in this folder |

Notes:
- The splits used in the paper are the CrystalNets-grouped folds in `data/splits/split_group/`, not the MOFid-grouped
  folds here.
- `group_id` numbers are assigned anew in every split run and are not comparable between data sets.
- log<sub>10</sub> K<sub>H</sub> comes from the `K_H(mmol/g) Pa)` column of the CoRE MOF 2024 water data (same values as Figure 1).
  For all 65 added structures, `log10_KH > -3` exactly when `KH_Label_binary = 1`.
- The CIF files are not included (CoRE MOF 2024, Zenodo).
