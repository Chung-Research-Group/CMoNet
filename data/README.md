# data

Data of the paper. The CIF files are not included (CoRE MOF 2024, https://zenodo.org/records/15055758); the model inputs
(graphs and grids of all structures) are on the GitHub release (`bash download_data.sh --only inputs`).

| Path | Content |
|---|---|
| `structures.csv` | One row per labeled structure that passed the stability checks (5,132; 2,674 without open metal sites): CoRE ID, CIF name, metals, open-metal-site flag, year, K_H and label, MOFid, CrystalNets topology, duplicate-group ids |
| `labels_v3.csv`, `target_v3.csv` | Labels (1 = hydrophilic, log10 K_H ≥ −3) and K_H (mmol g⁻¹ Pa⁻¹) of the 2,674 structures used in the paper |
| `target_v3_clip6_0.csv` | K_H with log10 K_H clipped to [−6, 0] (clipping control, `analysis/clipping/`) |
| `dataset_v3/` | Construction of the data set: filtering cascade, tables, lists of added and removed structures ([README](dataset_v3/README.md)) |
| `source_dataset_v1/` | The earlier 2,611-structure data set, kept because the final splits keep its fold assignment |
| `groups/groups_2676/` | Duplicate groups (metal, linker, CrystalNets topology) used for all splits; `groups_withOMS/` for the data set with open metal sites |
| `groups/crystalnets/`, `groups/cn_65/` | CrystalNets topology runs; `groups_paper_check/`, `cn_check5/`, `check5_ids.txt` = reproduction checks of the grouping |
| `splits/split_v2keep_cn/cv5_folds/` | The five grouped splits of the paper (70:10:20) |
| `splits/split_other/`, `splits/split_lnysc/`, `splits/split_withOMS_cn/`, `splits/time_split_control/` | Ungrouped and deposition-year splits, splits without Ln/Y/Sc, with open metal sites, and the old-to-new control |
| `norm_stats/` | Mean and standard deviation of the grid channels over the training structures of each split |
| `inputs/` | Inputs of the benchmark models (CGCNN, MOFormer, PMTransformer) and of the extra experiments ([README](inputs/features_withOMS_add/README.md) for the open-metal-site set) |
| `lists/` | The 2,674 structures, and the 228 structures added to the open-metal-site set |
| `timing_sample_30.csv` | The 30 structures of the timing benchmark (SI Table S18) |
| `bench_data_summary.json` | Per split, the number of structures each benchmark model can featurize |
