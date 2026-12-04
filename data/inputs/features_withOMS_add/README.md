
Dataset: 5,132 = paper R33 withOMS 4,906 - 2 removed + 228 added (163 with OMS, 65 without OMS = the stage B 65).
The input bundle is `withOMS_bundle/mefnet_v3_withOMS_add_20261126/`. CPU only.
Scripts are in `code/` here. Check outputs are in `../withOMS_check/`.

## Checks
- **Bundle (`c1_check_bundle.py`, `c1_summary.json`)**
  - MANIFEST: 231/231 files match in size and sha256. No extra files.
  - The 228 CIFs equal the 228-row list.
  - `Has_OMS`: 163 Yes and 65 No. No is exactly the rows with `in_v3_noOMS = 1`.
  - Those 65 are the stage B `added_65_vs_paper.csv` list, with the same labels and K_H. Their CIFs are byte-identical to `cifs_added65`.
  - `log10_KH > -3` matches the label for all 228. No value equals -3.
  - Against the paper 4,906: none of the 228 are in it, and both removed structures are. The removed labels equal the paper labels.
  - 4,906 - 2 + 228 = 5,132, the same id set as the v3 `id_prop_withOMS_binary.csv`. Labels differ: 0.
  - 228 added: 95 hydrophilic.
- **PACMAN charges (`c1_cif228_charges.csv`)**
  - All 228 CIFs have the `_atom_site_charge` column, with one finite charge per atom.
  - The atom-site columns are the same as in the 65.
  - Max |net charge| per cell: 1.24e-8.
- **Reproduction (`c3_repro5.csv`)**
  - Graphs and grids of 5 of the 65 were rebuilt from the withOMS bundle CIFs.
  - All arrays are identical to `features_65` (max |diff| 0).
- **Feature settings (`c3_link_summary.json`)**
  - Grid settings of the 163 equal those of all 2,295 R33 OMS grids: spacing ≤ 0.5, probe 1.4, radii, Ewald config.
  - Graph array widths are also identical.
- **CrystalNets (`c5_cn_check5.csv`)**
  - Re-run on 5 of the 65: identical to `grouping_cn/cn_65`, and the formulas are identical.
- **Grouping**
  - `make_groups_5132.py` with `ONLY_PAPER=1` reproduces `R33_oms/grouping/groups_4906` byte-identically.
  - The original `make_groups_4906.py` was also re-run (`grouping_cn/groups_withOMS/check_4906`) and gives the same files.
  - With the 228 added, the first 4,906 rows are byte-identical to groups_4906. No paper groups merge.
- **Norm stats (`c7_norm_repro.json`)**
  - `compute_norm_stats_B.py` on the R33 grids and splits reproduces `R33_oms/norm_stats` exactly.

## Inputs (163 new OMS structures)
- `graphs/` (163) comes from `../code/make_graphs_B.py`.
- `grids_fixed05/` (163) comes from `revision/code/features/generate_grids_fixed05.py` with its defaults, as `b3_make65.sh` (`code/c3_make163.sh`).
- There were 0 failures. Logs are in `logs/`.
- `graphs_all/` and `grids_all/` are symlinks for all 5,132:
  - 4,904 → `R33_oms/{graphs,grids_fixed05}`
  - 65 → `features_65`
  - 163 → here

## Labels and target (`code/c4_labels_target.py`, `../withOMS_check/c4_summary.json`)
- `labels_withOMS_5132.csv` (`mof_id,label`), 1,755 hydrophilic (0.342):
  - R33 labels for the 4,904
  - bundle labels for the 228
- `target_withOMS.csv` (`coreid,K_H(mmol/g) Pa)`) has **5,126 rows**:
  - Paper K_H source: `MEFNet_package/data/raw/ASR_water.csv`, equal to `fig1_data.csv` (2,609 noOMS) and to stage B `target_v3.csv` (2,674).
  - The bundle values for the 228 equal `ASR_water.csv`.
  - Label ⇔ log10 K_H > -3 for all 5,126.
- **6 paper OMS structures have no finite K_H in any available source.** They are listed in `target_missing_KH.csv`.
  - 2 are not in ASR_water.csv.
  - 4 have K_H NaN there (KH_Classes 'none').
  - Their labels come only from the internal KH_Classes.
  - They can be used for classification but not for regression.

## Grouping
- `../grouping_cn/groups_withOMS/split_assignment_new.csv` has 5,134 rows: the 5,132 plus the 2 removed. The removed stay in, as in groups_2676, so the paper groups form exactly as before.
- It has 3,317 groups, 3,316 of them on the 5,132.
- CrystalNets was run on the 163 (`code/c5_cn_163.sh`, `cn_163/`, 0 exceptions). The 65 reuse `grouping_cn/cn_65`.

## Split (`../split_withOMS_cn/cv5_folds/split_fold{0-4}.json`, `code/c6_split_withOMS_cn.py`)
- This is the rule of `b8_split_cn.py`.
- The 4,904 kept the paper R33 fold roles. 0 changed.
- The 228 added:
  - (a) 10 are in existing CN groups and follow the paper roles, with 0 conflicts.
  - (b) 40 are in 228-only groups.
  - (c) 178 are singletons.
  - (b) and (c) are placed whole-group and class-balanced, with numpy default_rng(42).
- Each structure is in test exactly once.
- CN leakage (train-test, val-test, train-val) is 0 in every fold, for both the paper split and the new split.
- Per fold: train 3,592–3,595, val 512, test 1,025–1,028. The added structures in test per fold are 48/45/45/42/48.
- Hydrophilic share is 0.341–0.343 in every set (paper 0.338).
- The table is in `../withOMS_check/c6_split_table.md`. MOFid(v3) leaks are shown for information and none involves an added structure.

## Norm stats
- `../norm_withOMS_cn/withoms_fold{0-4}.json` hold the train structures of each fold over `grids_all/` (`code/c7_norm.sh`).
