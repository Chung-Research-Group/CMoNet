# data

Data of the paper. How it was built from CoRE MOF 2024: [`scripts/dataset/`](../scripts/dataset/README.md). The CIF
files are not included (CoRE MOF 2024, https://zenodo.org/records/15055758); the model inputs (graphs and grids of all
structures) are on the GitHub release (`bash download_data.sh --only inputs`).

| Path | Content |
|---|---|
| `structures.csv` | One row per labeled structure that passed the structure checks (5,132; 2,674 without open metal sites, `in_dataset`): CoRE ID, CIF name, metals, open-metal-site flag, deposition year, K<sub>H</sub> class and label, MOFid, MOFClassifier score, topology (database and CrystalNets), duplicate-group ids |
| `labels.csv`, `target.csv` | Labels (1 = hydrophilic, log<sub>10</sub> K<sub>H</sub> ≥ −3) and K<sub>H</sub> (mmol g⁻¹ Pa⁻¹) of the 2,674 structures used in the paper |
| `target_clip6_0.csv` | K<sub>H</sub> with log<sub>10</sub> K<sub>H</sub> clipped to [−6, 0] (Section 3.1, `analysis/model_choices/clipping/`) |
| `raw/ASR_water.csv` | Water Henry's constants of the CoRE MOF 2024 all-solvent-removed (ASR) structures (input of `scripts/dataset/step2_filter.py`) |
| `filtered/` | Structure checks and labels: tables after each filtering stage, MOFClassifier scores, MOFid strings ([README](filtered/README.md)) |
| `groups/` | Duplicate groups ([README](groups/README.md)) |
| `splits/` | Grouped splits of the paper and the splits of the additional experiments ([README](splits/README.md)) |
| `norm_stats/` | Mean and standard deviation of the grid channels over the training structures of each split (`norm_group/` = grouped splits, `norm_other/` = ungrouped and deposition-year splits, `norm_lnysc/`, `norm_withOMS/`, `norm_withOMS_reg/`, `time_split_control/`) |
| `inputs/` | Inputs of the benchmark models (CGCNN (crystal graph convolutional neural network), MOFormer, PMTransformer) and the data set with open metal sites ([README](inputs/README.md)) |
| `inputs_available.csv` | For each of the 2,674 structures: label and whether a graph, grid, CGCNN graph, PMTransformer input and MOFid-v1 exist |
| `bench_data_summary.json` | Per grouped split and set: number of structures each benchmark model can process |
| `release_manifest.tsv` | Files on the GitHub release with their size and sha256 checksum (used by `download_data.sh`) |
