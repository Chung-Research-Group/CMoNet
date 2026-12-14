# Step-by-step guide

This guide runs the whole CMoNet workflow on 20 example structures, on a CPU, in a few minutes. Run every command from
the repository folder. To use your own MOFs, replace the example files with yours (Step 1) and run the same commands.

The examples are 20 MOFs from the literature-SI subset of the CoRE MOF 2024 database
(https://zenodo.org/records/15055758), unmodified; the CIFs contain PACMAN partial charges (`_atom_site_charge`).

| File | Content |
|---|---|
| `cifs/` | 20 CIFs, 34–132 atoms each |
| `labels_regression.csv` | `id`, `log_KH` (log10 of the Henry's constant of water, mmol g⁻¹ Pa⁻¹, from the database); 10 hydrophilic (≥ −3) and 10 hydrophobic |
| `structures.csv` | `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, `natoms`, `source` |

This guide runs the whole workflow on the 20 example structures in `examples/`, on a CPU, in a few minutes. Run every
command from the repository folder. To use your own MOFs, replace the example files with yours (Step 1) and run the same
commands.

## Step 1. Prepare the input files

CMoNet needs two kinds of files.

**(a) CIF files with partial charges**, one per structure, named `<id>.cif`. Every atom site needs a charge in
`_atom_site_charge`. A CIF without it stops Step 2 with an error. Assign charges first, for example with PACMAN
(https://github.com/mtap-research/PACMAN-charge), which writes `_atom_site_charge`; the paper used PACMAN charges.
The examples are in `examples/cifs/`:

```
data_2020[Co][sql]2[ASR]3
...
loop_
  _atom_site_type_symbol
  _atom_site_label
  _atom_site_symmetry_multiplicity
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  _atom_site_occupancy
  _atom_site_charge
  ...
```

**(b) A label CSV** with an id column (`id`, `mof_id`, `coreid` or `name`, equal to the CIF name without `.cif`) and
log10 of the Henry's constant of water, K_H (mmol g⁻¹ Pa⁻¹). A structure is hydrophilic when log10 K_H ≥ −3. A label
file is needed for training, not for prediction. `examples/labels_regression.csv`:

```
id,log_KH
2020[Co][sql]2[ASR]3,-2.5609
2020[Co][sql]2[ASR]4,-1.9948
...
```

If your file holds K_H itself, add `--log10` to `train.py`, `tune.py`, and `predict.py`.

**(c) Optional: a structure CSV** for grouping duplicate MOFs in Step 3, with MOFid strings and metal types
(`examples/structures.csv`: `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, ...) or with your own group column.

## Step 2. Make the graphs and grids

```bash
python generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
```

Expected output:

```
Done. Success: 20, Failed: 0
...
[done] ... ok=20 fail=0 wall=2.8s
```

| Output | Content |
|---|---|
| `data/graphs/<id>.npz` | Charged crystal graph: `atom_fea` (atoms × 92), `charges` (atoms), `nbr_fea` (atoms × 12 × 41: Gaussian expansion of the distance to the 12 nearest neighbours within 8 Å), `nbr_fea_idx`, `volume` (Å³) |
| `data/grids/<id>.npz` | Electrostatic grid: `grid` (4 × n1 × n2 × n3: potential and the three field components from Ewald summation, α = 0.25 Å⁻¹, on a 0.5 Å grid; 0 at inaccessible points), `accessible` (points farther than the atomic radius + 1.4 Å from every framework atom), `lattice`, settings |
| `data/grids_stats.csv` | Grid size, accessible points, and time per structure |
| `data/grids_failed.csv` | Structures that failed, with the error |

The grid values are raw; training standardizes them with the statistics of the training structures. The time per
structure grows with the cell size, so use more `--workers` for large sets. The files contain no atomic coordinates.

## Step 3. Split the data

Duplicate structures of the same MOF must stay in the same subset; otherwise the test set contains copies of training
structures. `split_group.py` groups structures with the same metal, linkers, and topology from their MOFid and
splits by group, stratified by class:

```bash
python split_group.py --labels examples/labels_regression.csv --structures examples/structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --n_folds 5 --outdir data/split
```

Expected output:

```
structures 20   groups 16
split     structures   groups   hydrophobic/hydrophilic
train             12        9   6/6
val                4        3   2/2
test               4        4   2/2
```

| Output | Content |
|---|---|
| `data/split/split.json` | `train`, `val`, `test` ids |
| `data/split/split_assignment.csv` | `id`, `group_id`, `split` (the group file of Steps 4–6) |
| `data/split/duplicate_groups.csv` | Groups with more than one structure (here four pairs) |
| `data/split/split_log.txt` | The printed summary |

`--n_folds 5` gives 3:1:1 (training:validation:test); the default 10 gives 8:1:1. With your own groups, use
`--group_col <column>` instead of the MOFid options. Without grouping options every structure is its own group;
`split_random.py --labels <file>` makes a random split.

## Step 4. Tune the hyperparameters (optional)

```bash
python tune.py --output results/tune --n_trials 3 --max_epochs 3 --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

Each trial trains one model and is scored by the validation ROC-AUC; the test set is not used. The paper used 100
trials of up to 100 epochs (the defaults: drop `--n_trials` and `--max_epochs`). Output: `results/tune/best_params.json`
(the best hyperparameters, input of Step 5) and `all_trials.csv`. Without this step, Step 5 uses the hyperparameters of
the final CMoNet of the paper.

## Step 5. Train

```bash
python train.py --run_name example --params_json results/tune/best_params.json --max_epochs 10 --patience 10 \
    --label_file examples/labels_regression.csv --split_file data/split/split.json \
    --group_file data/split/split_assignment.csv
```

Expected output (one line per epoch, then the test metrics):

```
epoch 001 | loss ... | val MAE ... | val ROC-AUC ... | 2.6 s
...
test mae       material ...   structure ...
...
saved to results/train/example
```

| Output in `results/train/example/` | Content |
|---|---|
| `best.pt` | Weights of the epoch with the best validation ROC-AUC |
| `config.json` | All settings of the run |
| `norm_stats.json` | Grid mean and standard deviation over the training structures |
| `history.json` | Training loss, validation MAE and ROC-AUC per epoch |
| `results.json` | Test MAE, RMSE, R², Spearman, ROC-AUC, accuracy, MCC, recall (structure and material level) |
| `test_predictions.csv` | `id`, `group_id`, `y_true`, `log10_KH_true`, `log10_KH_pred` |

A material is the mean over the duplicate structures of one group. With 20 structures and 10 epochs the metrics are
not meaningful; the defaults (300 epochs, patience 30) are those of the paper.

## Step 6. Evaluate and predict

Evaluate the model of Step 5 on its test set:

```bash
python predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
    --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
    --output results/train/example/test_pred.csv
```

Predict with the trained CMoNet of the paper (15 models: 5 splits × 3 seeds; no label file needed):

```bash
python predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv
```

`results/predictions.csv` (one column per model, then):

```
id                    log10_KH_pred_mean  log10_KH_pred_std  class
2016[Fe][hcb]2[ASR]1              -4.968              0.414  hydrophobic
2017[Zn][sql]2[ASR]4              -2.503              0.536  hydrophilic
...
```

`class` is hydrophilic when the mean prediction is −3 or higher; `log10_KH_pred_std` is the spread of the 15 models.
The example structures belong to the dataset of the paper, so most of the 15 models were trained on them; the values
above check that the workflow runs, not the accuracy. For each structure, the three models whose test set contained it
reproduce the stored predictions of the paper to within 1e-3.

## Step 7. Your own MOFs

1. Put your CIFs with partial charges in one folder (Step 1a).
2. Only prediction: Step 2 with `--cif_dir <your folder>`, then the second command of Step 6.
3. Training on your data: write a label CSV (Step 1b), then Steps 2–6 with your files in place of the examples.

All options of every script are listed at the end of this page and with `--help`.

## All commands of the example

```bash
python generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4

python split_group.py --labels examples/labels_regression.csv --structures examples/structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --n_folds 5 --outdir data/split

python tune.py --output results/tune --n_trials 3 --max_epochs 3 --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv

python train.py --run_name example --params_json results/tune/best_params.json --max_epochs 10 --patience 10 \
    --label_file examples/labels_regression.csv --split_file data/split/split.json \
    --group_file data/split/split_assignment.csv

python predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
    --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
    --output results/train/example/test_pred.csv

python predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv
```

## Runs of the paper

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

The same split with the scripts of Steps 4–6: `train.py --label_file data/target_v3.csv --target_col
"K_H(mmol/g) Pa)" --log10 --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json --group_file
data/groups/groups_2676/split_assignment_new.csv --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json
--graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all`.

**Paths.** The paper's scripts were run on one server where all files lived under one project folder. Paths in their
code are written as `legacy('<old location>')`; `cmonet/release_paths.py` maps them to this layout through
`cmonet/path_map.tsv`. `CMONET_ROOT` is this folder (found from the marker file `.cmonet_root`, or set as an
environment variable). PMTransformer was run in a separate environment (`environment/conda_ysh_pmt3.yml`).

## Options reference

Every script prints its options with `--help`. Options not given keep their defaults.

<details>
<summary><b><code>generate_graphs.py</code></b>: CIF → charged crystal graph (<code>&lt;id&gt;.npz</code>)</summary>

| Option | Default | Description |
|---|---|---|
| `--cif_dir` | required | Folder with the CIFs (with `_atom_site_charge`). |
| `--output_dir` | `data/graphs` | Folder for the graph files. |
| `--radius` | `8.0` | Neighbour search radius in Å. |
| `--max_num_nbr` | `12` | Neighbours kept per atom (the nearest within `--radius`). |
| `--limit` | all | Only the first N CIFs. |

</details>

<details>
<summary><b><code>generate_grids.py</code></b>: CIF → electrostatic grid (<code>&lt;id&gt;.npz</code>)</summary>

| Option | Default | Description |
|---|---|---|
| `--cif_dir` | required | Folder with the CIFs (with `_atom_site_charge`). |
| `--output_dir` | `data/grids` | Folder for the grid files; `<output_dir>_stats.csv` and `<output_dir>_failed.csv` are written next to it. |
| `--workers` | `4` | Parallel processes. |
| `--only` | all | Only these ids. |

The grid spacing (0.5 Å), probe radius (1.4 Å), and Ewald settings are those of the trained models and are fixed in
`cmonet/features/generate_grids_fixed05.py` and `cmonet/features/grid_core.py`.

</details>

<details>
<summary><b><code>split_group.py</code></b>: training/validation/test split that keeps duplicate MOFs together</summary>

| Option | Default | Description |
|---|---|---|
| `--labels` | required | Label CSV. |
| `--target_col` | first column after the id | log10 K_H column. |
| `--threshold` | `-3` | Class boundary used for stratification. |
| `--outdir` | `data/split` | Output folder. |
| `--id_col` | `id` | Id column in the label CSV and in `--structures`. |
| `--structures` | none | CSV with one row per structure and the grouping columns below. Without it every structure is its own group. |
| `--group_col` | none | Column of `--structures` with an existing group id. |
| `--mofid_v1_col`, `--mofid_v2_col` | none | Columns with MOFid-v1 / v2 strings. Structures with the same metal, linkers, and topology under either version form one group. |
| `--metal_col` | none | Column with the metal types; required with the MOFid columns. |
| `--refcode_col` | none | Column cross-checked against the end of the MOFid string. |
| `--n_folds` | `10` | Number of folds: one validation, one test, the rest training. `10` gives 8:1:1, `5` gives 3:1:1. |
| `--seed` | `42` | Seed of the split. |

</details>

<details>
<summary><b><code>split_random.py</code></b>: random split without grouping</summary>

| Option | Default | Description |
|---|---|---|
| `--labels` | required | Label CSV. |
| `--target_col`, `--threshold` | first column after the id, `-3` | Class used for stratification. |
| `--outdir` | `data/split_random` | Output folder. |
| `--id_col` | `id` | Id column. |
| `--val_frac`, `--test_frac` | `0.1`, `0.1` | Fractions of the validation and test sets. |
| `--seed` | `42` | Seed of the split. |

</details>

<details>
<summary><b><code>train.py</code></b>: train one model</summary>

Data and output:

| Option | Default | Description |
|---|---|---|
| `--run_name` | required | Run folder name; results go to `<result_dir>/<run_name>/`. |
| `--result_dir` | `results/train` | Parent folder of the run folders. |
| `--label_file` | required | Label CSV. |
| `--target_col` | first numeric column | log10 K_H column. |
| `--log10` | off | The target column holds K_H; its log10 is used. |
| `--split_file` | required | `split.json` from `split_group.py` or `split_random.py`. |
| `--group_file` | none | CSV with `id` and `group_id` (`split_assignment.csv`). Without it every structure is its own group. |
| `--graph_dir`, `--grid_dir` | `data/graphs`, `data/grids` | Input folders. Structures without input files are skipped and reported. |
| `--norm_stats_file` | computed | Grid statistics of this split; by default computed from the training structures. |
| `--threshold` | `-3` | Hydrophilic when log10 K_H ≥ threshold (classes for the loss weights and the classification metrics). |

Model and training:

| Option | Default | Description |
|---|---|---|
| `--fusion_type` | `gcca` | Grid pooling: `gcca` (graph-conditioned cross-attention, final CMoNet), `gate` (graph-conditioned gate), `none` (mean pooling). |
| `--no_grid`, `--no_graph`, `--no_volume`, `--no_charge` | off | Ablations: remove the grid branch, the graph branch, the volume input, or the partial-charge embedding. |
| `--params_json` | paper, split 1 | `best_params.json` from `tune.py`, or a file in `configs/regression/params_exp2/`. |
| `--batch_size` | from `--params_json` | Structures per batch. |
| `--max_epochs`, `--patience` | `300`, `30` | Epoch budget and early stopping. |
| `--select_by` | `auc` | Epoch selection by the material-level validation ROC-AUC (paper) or MAE. With one class in the validation set, MAE is used. |
| `--seed` | `42` | Training seed. |
| `--num_workers` | `2` | Data-loading processes. |
| `--device` | `cuda` if available | `cpu` or `cuda`. |

</details>

<details>
<summary><b><code>tune.py</code></b>: Optuna hyperparameter search</summary>

| Option | Default | Description |
|---|---|---|
| `--output` | required | Output folder (`best_params.json`, `all_trials.csv`, `norm_stats.json`). |
| `--n_trials` | `100` | Number of trials. |
| `--max_epochs`, `--patience` | `100`, `10` | Budget of each trial. |
| `--seed` | `42` | Training seed of each trial (the sampler seed is 42). |
| Data and model options | as in `train.py` | The search space follows the model: graph or grid parameters are skipped when that branch is off, and the number of attention heads is tuned only for `gcca`. |

</details>

<details>
<summary><b><code>predict.py</code></b>: predict with trained models</summary>

| Option | Default | Description |
|---|---|---|
| `--graph_dir`, `--grid_dir` | required | Input folders. |
| `--output` | required | Output CSV. |
| `--model_dir` | the 15 final CMoNet models | One or more run folders with `config.json` and `best.pt` (`train.py` output or `results/runs/...`). |
| `--ids` | every graph in `--graph_dir` | Structure ids to predict. |
| `--split_file` + `--subset` | none, `test` | Predict one subset of a split. |
| `--label_file`, `--target_col`, `--log10` | none | Evaluate against these targets; metrics go to `<output>_metrics.json`. |
| `--group_file` | none | Adds material-level metrics. |
| `--threshold` | `-3` | Class boundary. |
| `--batch_size` | `8` | Structures per batch (speed and memory only). |
| `--device` | `cuda` if available | `cpu` or `cuda`. |

</details>

