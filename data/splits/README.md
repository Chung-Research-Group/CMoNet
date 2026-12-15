# Splits

Each `split_fold{k}.json` holds the `train`, `val` and `test` structure ids (input of `scripts/train.py --split_file`)
and a short description. How grouped folds are made: `scripts/dataset/step6_splits.py`.

| Path | Content |
|---|---|
| `split_group/cv5_folds/` | The five grouped splits of the paper (2,674 structures, 70:10:20) |
| `split_other/` | Ungrouped 5-fold split (Figure 4, Figure S8) and deposition-year split (Table S22) ([README](split_other/README.md)) |
| `split_lnysc/` | Grouped folds without structures containing Ln, Y or Sc (Table S23) ([README](split_lnysc/README.md)) |
| `split_withOMS/` | Grouped folds of the data set with open metal sites (Table S23): `cv5_folds/` = 5,132 structures, `cv5_folds_reg/` = the 5,126 with a finite K<sub>H</sub> |
| `time_split_control/` | Control of the deposition-year split (Table S22): `split_old.json` (held-out older MOFs, `test_old`, and the newer MOFs, `test_new`), `split_new_fold{k}.json` (five-fold split of the newer MOFs), `split_sizes.csv` |
