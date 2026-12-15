# Splits

Each `split_fold{k}.json` holds the `train`, `val` and `test` structure ids (input of `scripts/train.py --split_file`).
How the grouped folds are made: `scripts/dataset/step6_splits.py` and `step6b_extend_splits.py`.

| Path | Content |
|---|---|
| `split_group/cv5_folds/` | The five grouped splits of the paper (2,674 structures, 70:10:20); `split_group/split_8_1_1/` = a grouped 8:1:1 split; `split_group/assignment_65.csv` = how the 65 structures added to the earlier data set were placed |
| `split_other/` | Ungrouped 5-fold split and deposition-year split ([README](split_other/README.md)) |
| `split_lnysc/` | Grouped folds without Ln/Y/Sc structures ([README](split_lnysc/README.md)) |
| `split_withOMS_cn/` | Grouped folds of the data set with open metal sites (`cv5_folds/`: 5,132 structures; `cv5_folds_reg/`: the 5,126 with K<sub>H</sub>); `assignment_228.csv` = placement of the added structures |
| `time_split_control/` | Old-to-new control of the deposition-year split (rule in `split_old.json`) |
| `earlier/` | Splits of the earlier 2,611-structure data set, from which the final folds were extended: `group/` (grouped folds), `ungrouped/`, `split_8_1_1/`; `moformer/` = the same folds restricted to the structures MOFormer can process (`id_map.csv` maps its row ids) |
