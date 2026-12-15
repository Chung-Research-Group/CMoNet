# data

Data of the paper; how it was built from CoRE MOF 2024: [`scripts/dataset/`](../scripts/dataset/README.md). The CIF files are not included (CoRE MOF 2024, https://zenodo.org/records/15055758); the model inputs
(graphs and grids of all structures) are on the GitHub release (`bash download_data.sh --only inputs`).

| Path | Content |
|---|---|
| `structures.csv` | One row per labeled structure that passed the structure checks (5,132; 2,674 without open metal sites): CoRE ID, CIF name, metals, open-metal-site flag, year, K<sub>H</sub> and label, MOFid, CrystalNets topology, duplicate-group ids |
| `labels.csv`, `target.csv` | Labels (1 = hydrophilic, log<sub>10</sub> K<sub>H</sub> ≥ −3) and K<sub>H</sub> (mmol g⁻¹ Pa⁻¹) of the 2,674 structures used in the paper |
| `target_clip6_0.csv` | K<sub>H</sub> with log<sub>10</sub> K<sub>H</sub> clipped to [−6, 0] (clipping control, `analysis/clipping/`) |
| `filtered/` | The filtered data set: tables after each filtering stage, MOFClassifier scores, lists of added and removed structures ([README](filtered/README.md)) |
| `dataset_earlier/` | The earlier 2,611-structure data set (the final folds keep its fold assignment); `raw/ASR_water.csv` = water Henry's constants of CoRE MOF 2024 |
| `groups/` | Duplicate groups used for all splits, CrystalNets topologies and reduced formulas ([README](groups/README.md)) |
| `splits/split_group/cv5_folds/` | The five grouped splits of the paper (70:10:20); `splits/earlier/` = folds of the earlier data set |
| `splits/split_other/`, `splits/split_lnysc/`, `splits/split_withOMS_cn/`, `splits/time_split_control/` | Ungrouped and deposition-year splits, splits without Ln/Y/Sc, with open metal sites, and the old-to-new control |
| `norm_stats/` | Mean and standard deviation of the grid channels over the training structures of each split |
| `inputs/` | Inputs of the benchmark models (CGCNN, MOFormer, PMTransformer) and of the extra experiments ([README](inputs/features_withOMS_add/README.md) for the open-metal-site set) |
| `lists/` | The 2,674 structures, and the 228 structures added to the open-metal-site set |
| `timing_sample_30.csv` | The 30 structures of the timing benchmark (SI Table S18) |
| `bench_data_summary.json` | Per split, the number of structures each benchmark model can featurize |
