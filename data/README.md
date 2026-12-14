# data

Data of the paper; how it was built from CoRE MOF 2024: [`scripts/dataset/`](../scripts/dataset/README.md). The CIF files are not included (CoRE MOF 2024, https://zenodo.org/records/15055758); the model inputs
(graphs and grids of all structures) are on the GitHub release (`bash download_data.sh --only inputs`).

| Path | Content |
|---|---|
| `structures.csv` | One row per labeled structure that passed the structure checks (5,132; 2,674 without open metal sites): CoRE ID, CIF name, metals, open-metal-site flag, year, K_H and label, MOFid, CrystalNets topology, duplicate-group ids |
| `labels.csv`, `target.csv` | Labels (1 = hydrophilic, log10 K_H ≥ −3) and K_H (mmol g⁻¹ Pa⁻¹) of the 2,674 structures used in the paper |
| `target_clip6_0.csv` | K_H with log10 K_H clipped to [−6, 0] (clipping control, `analysis/clipping/`) |
| `filtered/` | The filtered data set: tables after each filtering stage, MOFClassifier scores, lists of added and removed structures ([README](filtered/README.md)) |
| `dataset_earlier/` | The earlier 2,611-structure data set (the final folds keep its fold assignment); `raw/ASR_water.csv` = water Henry's constants of CoRE MOF 2024 |
| `groups/groups_2676/` | Duplicate groups (metal, linker, CrystalNets topology) used for all splits; `groups_withOMS/` for the data set with open metal sites |
| `groups/earlier/`, `groups/cn_65/` | CrystalNets topology runs (2,611 + 65 structures) and reduced formulas; `groups/crystalnets/`, `groups_paper_check/`, `cn_check5/`, `check5_ids.txt` = checks of the grouping |
| `splits/split_group/cv5_folds/` | The five grouped splits of the paper (70:10:20); `splits/earlier/` = folds of the earlier data set |
| `splits/split_other/`, `splits/split_lnysc/`, `splits/split_withOMS_cn/`, `splits/time_split_control/` | Ungrouped and deposition-year splits, splits without Ln/Y/Sc, with open metal sites, and the old-to-new control |
| `norm_stats/` | Mean and standard deviation of the grid channels over the training structures of each split |
| `inputs/` | Inputs of the benchmark models (CGCNN, MOFormer, PMTransformer) and of the extra experiments ([README](inputs/features_withOMS_add/README.md) for the open-metal-site set) |
| `lists/` | The 2,674 structures, and the 228 structures added to the open-metal-site set |
| `timing_sample_30.csv` | The 30 structures of the timing benchmark (SI Table S18) |
| `bench_data_summary.json` | Per split, the number of structures each benchmark model can featurize |
