# Examples

Twenty MOFs from the literature-SI subset of the CoRE MOF 2024 database (https://zenodo.org/records/15055758). The
CIFs contain PACMAN partial charges (`_atom_site_charge`).

| File | Content |
|---|---|
| `cifs/` | 20 CIFs, 34–132 atoms each |
| `labels_regression.csv` | `id`, `log_KH` (log10 of the Henry's constant of water, mmol g⁻¹ Pa⁻¹, from the database); 10 hydrophilic (≥ −3) and 10 hydrophobic |
| `structures.csv` | `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, `natoms`, `source` |

All commands run from the repository folder. Sections 1–5 take a few minutes on a CPU.

## 1. Inputs: graphs and grids

```bash
python generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
```

| File | Content |
|---|---|
| `data/graphs/<id>.npz` | `atom_fea` (atoms × 92), `charges` (atoms), `nbr_fea` (atoms × 12 × 41, Gaussian expansion of the distance to the 12 nearest neighbours within 8 Å), `nbr_fea_idx` (atoms × 12), `volume` (Å³) |
| `data/grids/<id>.npz` | `grid` (4 × n1 × n2 × n3: potential and the three field components on a 0.5 Å grid, raw values, 0 at inaccessible points), `accessible` (n1 × n2 × n3, points farther than the atomic radius + 1.4 Å from every framework atom), `lattice`, `spacing`, settings |
| `data/grids_stats.csv`, `data/grids_failed.csv` | Grid size, accessible points, and time per structure; failed structures |

Every atom needs a partial charge; a CIF without `_atom_site_charge` stops both scripts. The graph and grid files
contain no atomic coordinates. These 20 structures take a few seconds.

## 2. Split

```bash
python split_group.py --labels examples/labels_regression.csv --structures examples/structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --n_folds 5 --outdir data/split
```

The 20 structures form 16 groups (four duplicate pairs). With 5 folds the split has 12 training, 4 validation, and 4
test structures, each half hydrophilic. `split_assignment.csv` lists the group and subset of each structure;
`duplicate_groups.csv` lists the groups with more than one structure. To use your own groups, give a group column
with `--group_col`; without grouping options, or with `split_random.py`, every structure is its own group.

## 3. Hyperparameter search

```bash
python tune.py --output results/tune --n_trials 3 --max_epochs 3 --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

The paper used 100 trials, up to 100 epochs with patience 10 each (the defaults). Each trial is scored by the
material-level validation ROC-AUC; the test set is not used. `best_params.json` is the input of `train.py`.

## 4. Training

```bash
python train.py --run_name example --params_json results/tune/best_params.json --max_epochs 10 --patience 10 \
    --label_file examples/labels_regression.csv --split_file data/split/split.json \
    --group_file data/split/split_assignment.csv
```

Without `--params_json` the hyperparameters of the final CMoNet on split 1 of the paper are used; without
`--max_epochs` and `--patience`, 300 and 30. The grid is standardized with the channel mean and standard deviation over
the accessible points of the training structures (`norm_stats.json` in the run folder). The run folder
`results/train/example/` holds `best.pt`, `config.json`, `norm_stats.json`, `history.json`, `results.json`, and
`test_predictions.csv`. With 20 structures the metrics are not meaningful.

## 5. Prediction

```bash
# the 15 trained CMoNet models of the paper
python predict.py --graph_dir data/graphs --grid_dir data/grids --output examples/predictions.csv \
    --label_file examples/labels_regression.csv --group_file data/split/split_assignment.csv

# the model of section 4 on the test set of its split
python predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
    --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
    --output results/train/example/test_pred.csv
```

`predictions.csv` has one row per structure: the prediction of each of the 15 models (5 splits × 3 seeds), their mean
(`log10_KH_pred_mean`) and standard deviation, and the class from the mean (hydrophilic when ≥ −3). Each model
standardizes the grid with the statistics of its own training set.

These 20 structures belong to the dataset of the paper, so each was in the training set of most of the 15 models and
the metrics printed here are not a test of accuracy. For each structure, the prediction of the three models whose test
set contained it agrees with the stored value in `results/runs/regression/group/best_gcca_f*_s*/test_predictions.csv`
to within 1e-3, which checks that the graph, grid, and prediction steps reproduce the paper.

## 6. Runs of the paper

Download the inputs of the paper first (`bash download_data.sh --only inputs`; 2,674 structures). The command that
trained the model of split 1, seed 22 (`results/runs/regression/group/best_gcca_f0_s22`):

```bash
export CMONET_ROOT=$(pwd)
python scripts/train_tune/train_reg_B.py --run_name best_gcca_f0_s22 --seed 22 --fusion_type gcca \
    --params_json configs/regression/params_exp2/group/best_gcca_fold0.json \
    --label_file data/labels_v3.csv --target_file data/target_v3.csv \
    --graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all --grid_format fixed05 \
    --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json \
    --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json \
    --group_file data/groups/groups_2676/split_assignment_new.csv --result_dir results/runs/retrain
```

Splits 1–5 are `fold0`–`fold4`; the seeds are 22, 32, and 42. The commands of every run, including the ablations
(`--no_grid`, `--no_graph`, `--no_volume`, `--no_charge`, `--fusion_type gate` or `none`), are in the job lists in
`configs/regression/` (`jobs_B_final.tsv`, `gcca_main/jobs.tsv`). GPU operations are not deterministic, so a retrained
run differs slightly from the stored one.

Hyperparameter search of the paper (Optuna, 100 trials per split):

```bash
python scripts/train_tune/tune_reg_fold.py --fusion_type gcca --n_trials 100 --max_epochs 100 --patience 10 \
    --label_file data/labels_v3.csv --graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all \
    --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json \
    --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json \
    --group_file data/groups/groups_2676/split_assignment_new.csv --output tuning/gcca_fold0
```

The same split with the scripts of sections 3–5: `train.py --label_file data/target_v3.csv --target_col
"K_H(mmol/g) Pa)" --log10 --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json --group_file
data/groups/groups_2676/split_assignment_new.csv --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json
--graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all`.

## 7. Your own data

1. CIFs with partial charges (for example from PACMAN) in one folder, named `<id>.cif`.
2. A label CSV with `id` and log10 K_H (or K_H with `--log10`), as `examples/labels_regression.csv`.
3. Graphs and grids (section 1), a split (section 2; duplicate groups from MOFid or your own group column).
4. Tuning and training (sections 3 and 4), then prediction (section 5).

To only predict, steps 1 and 3 (graphs and grids) and `predict.py` are enough; no labels are needed.
