# Examples

## Example structures

Twenty MOFs from the literature-SI subset of the CoRE MOF 2024 database (https://zenodo.org/records/15055758). The
CIFs contain PACMAN partial charges (`_atom_site_charge`).

| File | Content |
|---|---|
| `cifs/` | 20 CIFs |
| `structures.csv` | `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, `natoms`, `source` |
| `labels_regression.csv` | `id`, `log_KH` (log10 of the Henry's constant of water, mmol g⁻¹ Pa⁻¹, from the database) |

All commands below run from the repository root with `export CMONET_ROOT=$(pwd)`.

## 1. Inputs of CMoNet

| Input | Made by | Content |
|---|---|---|
| Charged crystal graph | `cmonet/features/generate_graphs.py` | `<id>.npz`: atom features (92), partial charges, 12 nearest neighbors within 8 Å with a Gaussian expansion of the distance (41 features), cell volume |
| Electrostatic grid | `cmonet/features/generate_grids_fixed05.py` | `<id>.npz`: potential and field `[phi, E_x, E_y, E_z]` on a grid with 0.5 Å spacing, Ewald summation (α = 0.25 Å⁻¹), values only at the accessible points (farther than the atomic radius + 1.4 Å from every framework atom), and the accessibility mask |

Every atom needs a partial charge in `_atom_site_charge`; a CIF without it stops both scripts. Assign charges first,
for example with PACMAN (https://github.com/mtap-research/PACMAN-charge). The graph and grid files contain no atomic
coordinates.

```bash
python cmonet/features/generate_graphs.py --cif_dir examples/cifs --output_dir examples/graphs \
    --atom_init cmonet/features/atom_init.json
python cmonet/features/generate_grids_fixed05.py --cif_dir examples/cifs --out_dir examples/grids --workers 4 \
    --stats_csv examples/grid_stats.csv --failed_csv examples/grid_failed.csv
```

`grid_stats.csv` lists, for each structure, the grid size, the number of accessible points, and the time taken;
`grid_failed.csv` lists structures that failed. These 20 structures take a few seconds on four CPU cores.

## 2. Predict with the trained CMoNet

```bash
python scripts/predict.py --graph_dir examples/graphs --grid_dir examples/grids --out examples/predictions.csv
```

`predict.py` runs the 15 trained CMoNet (GCCA) models (`results/runs/regression/group/best_gcca_f*_s*`, 5 splits ×
3 seeds). Each standardizes the grid with the statistics of its own training set, as in training. `predictions.csv`
has one row per structure: the prediction of each model, their mean (`log10_KH_pred_mean`) and standard deviation,
and the class from the mean (hydrophilic when the predicted log10 K_H is −3 or higher). It runs on a CPU; use
`--device cuda` for a GPU and `--runs` to choose other trained runs.

These 20 structures belong to the dataset of the paper, so each was in the training set of most of the 15 models,
and the mean prediction is not a test of accuracy. For each structure, the prediction of the three models whose test
set contained it agrees with the stored value in `results/runs/regression/group/best_gcca_f*_s*/test_predictions.csv`
to within 1e-3, which checks that the graph, grid, and prediction steps reproduce the paper.

## 3. Retrain CMoNet on a split of the paper

Download the graph and grid inputs first (`bash download_data.sh --only inputs`). The command that trained the model of
split 1, seed 22 (`results/runs/regression/group/best_gcca_f0_s22`):

```bash
python scripts/train_tune/train_reg_B.py --run_name best_gcca_f0_s22 --seed 22 --fusion_type gcca \
    --params_json configs/regression/params_exp2/group/best_gcca_fold0.json \
    --label_file data/labels_v3.csv --target_file data/target_v3.csv \
    --graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all --grid_format fixed05 \
    --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json \
    --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json \
    --group_file data/groups/groups_2676/split_assignment_new.csv \
    --result_dir results/runs/retrain
```

Splits 1–5 are `fold0`–`fold4`; the seeds are 22, 32, and 42. The command for every run of the paper, including the
ablation variants (`--no_grid`, `--no_graph`, `--no_volume`, `--no_charge`, `--fusion_type gate` or `none`), is in the
job lists in `configs/regression/` (`jobs_B_final.tsv`, `gcca_main/jobs.tsv`). Training uses the loss weighted by
duplicate group, selects the epoch by the validation ROC-AUC (up to 300 epochs, patience 30), and writes
`config.json`, `results.json`, `test_predictions.csv`, `history.json`, and `best.pt`. GPU operations are not
deterministic, so a retrained run differs slightly from the stored one.

Hyperparameter search (Optuna, 100 trials per split; the search space is in the script):

```bash
python scripts/train_tune/tune_reg_fold.py --fusion_type gcca --n_trials 100 --max_epochs 100 --patience 10 \
    --label_file data/labels_v3.csv --graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all \
    --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json \
    --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json \
    --group_file data/groups/groups_2676/split_assignment_new.csv --output tuning/gcca_fold0
```

See `python scripts/train_tune/tune_reg_fold.py --help` for the remaining options.

## 4. Train on your own data

| File | Format |
|---|---|
| Labels | CSV with `mof_id`, `label` (1 = hydrophilic, log10 K_H > −3; 0 = hydrophobic), as `data/labels_v3.csv` |
| Targets | CSV with `coreid`, `K_H(mmol/g) Pa)` (Henry's constant, mmol g⁻¹ Pa⁻¹), as `data/target_v3.csv` |
| Groups | CSV with the structure id and its duplicate group, as `data/groups/groups_2676/split_assignment_new.csv` |
| Split | JSON with the `train`, `val`, and `test` ids, as `data/splits/split_v2keep_cn/cv5_folds/split_fold0.json` |
| Grid statistics | JSON with the channel `mean` and `std` over the accessible points of the training structures and the training ids (`train_ids`, `train_ids_sha256`), as `data/norm_stats/norm_v2keep_cn/cv5_fold0.json`; made by `cmonet/compute_norm_stats.py` |

Duplicate structures of the same MOF should share a group so that they fall in the same subset. The groups of the
paper were built from the metal, the linkers, and the CrystalNets topology (`scripts/group_key/`), and the grouped
folds with `scripts/splits/make_folds.py` (stratified group k-fold). Then train with `train_reg_B.py` as in section 3,
with your files in place of the paper's.
