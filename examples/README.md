# Step-by-step guide

The whole CMoNet workflow on 20 example structures, on a CPU, in a few minutes. Run every command from the repository
folder; for your own MOFs, replace the example files (Step 1). The example target is log<sub>10</sub> K<sub>H</sub> of
water with the class boundary of the paper (`--threshold -3`); for other properties see [Other properties](#other-properties).

| File in `examples/` | Content |
|---|---|
| `cifs/` | 20 CIFs (Crystallographic Information Files) from the Supporting-Information subset of the CoRE MOF 2024
database (Computation-Ready, Experimental MOFs) (https://zenodo.org/records/15055758), unmodified, with PACMAN charges |
| `labels_regression.csv` | `id`, `log_KH` (log<sub>10</sub> K<sub>H</sub> of water, mmol g⁻¹ Pa⁻¹); 10 hydrophilic (≥ −3), 10 hydrophobic |
| `structures.csv` | `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, `natoms`, `source` |

## Step 1. Prepare the input files

- **CIFs with partial charges**, one per structure, named `<id>.cif`, with a charge for every atom in
  `_atom_site_charge` (for example from PACMAN, https://github.com/mtap-research/PACMAN-charge, as in the paper).
  Without it Step 2 stops with an error.
- **A label CSV** (for training only): an id column (`id`, `mof_id`, `coreid` or `name`, the CIF name without `.cif`)
  and the target. If your file holds K<sub>H</sub> itself, add `--log10` to `train.py`, `tune.py`, and `predict.py`.

  ```
  id,log_KH
  2020[Co][sql]2[ASR]3,-2.5609
  ...
  ```
- **Optional: a structure CSV** for grouping duplicate MOFs in Step 3, with MOFid strings and metal types or your own
  group column.

## Step 2. Make the graphs and grids

```bash
python scripts/generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python scripts/generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
```

| Output | Content |
|---|---|
| `data/graphs/<id>.npz` | Charged crystal graph: `atom_fea` (atoms × 92), `charges` (atoms), `nbr_fea` (atoms × 12 × 41: distances of the 12 nearest neighbours within 8 Å), `nbr_fea_idx` (atoms × 12), `volume` (Å³) |
| `data/grids/<id>.npz` | `grid` (4 × n1 × n2 × n3: Ewald potential and field, about 0.5 Å spacing, 0 at inaccessible points), `accessible` (n1 × n2 × n3, 1.4 Å probe), `lattice` (3 × 3, Å), `spacing`, and the settings used |
| `data/grids_stats.csv` | One row per structure: atoms, grid size, accessible fraction, time |
| `data/grids_failed.csv` | Structures that failed, with the error (empty here) |

The grids are raw; training standardizes them with the training structures.

## Step 3. Split the data

Duplicate structures of one MOF must stay in the same subset, or the test set contains copies of training structures.
`split_group.py` groups structures with the same metal, linkers, and topology (from the MOFid) and splits by group:

```bash
python scripts/split_group.py --labels examples/labels_regression.csv --structures examples/structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --n_folds 5 --threshold -3 \
    --outdir data/split
```

| Output in `data/split/` | Content |
|---|---|
| `split.json` | Ids of the training, validation and test structures (here 12, 4, 4 in 9, 3, 4 groups; half of each per class) |
| `split_assignment.csv` | `id`, `group_id`, `split`: the group file of Steps 4–6 |
| `duplicate_groups.csv` | Groups with more than one structure: `group_id`, `n`, `split`, `ids` (here 4 groups) |
| `split_log.txt` | Settings and the counts above |

`--n_folds 5` gives 3:1:1, the default 10 gives 8:1:1. Use `--group_col <column>` for your own groups;
`split_random.py --labels <file>` makes a random split.

## Step 4. Tune the hyperparameters (optional)

```bash
python scripts/tune.py --output results/tune --n_trials 3 --max_epochs 3 --label_file examples/labels_regression.csv \
    --threshold -3 --target_name log10_KH \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

| Output in `results/tune/` | Content |
|---|---|
| `best_params.json` | Best hyperparameters, their validation score, and the task and files used |
| `all_trials.csv` | One row per trial: score, hyperparameters, time, state |
| `norm_stats.json` | Grid statistics of the training structures |

Trials are scored on the validation set (here the ROC-AUC, area under the receiver operating characteristic curve); the test set is not used. The paper used the defaults (100
trials, up to 100 epochs). Without this step, Step 5 uses the hyperparameters of the final CMoNet.

## Step 5. Train

```bash
python scripts/train.py --run_name example --params_json results/tune/best_params.json --max_epochs 10 --patience 10 \
    --label_file examples/labels_regression.csv --threshold -3 --target_name log10_KH \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

| Output in `results/train/example/` | Content |
|---|---|
| `best.pt` | Weights of the epoch with the best validation score |
| `config.json`, `task.json`, `norm_stats.json` | Settings, task (read by `predict.py`), grid statistics |
| `history.json` | Per epoch: `train_loss`, `val_score`, `lr`, `val_mae_material`, `val_auc_material` |
| `results.json` | Test mean absolute error (MAE), root-mean-square error (RMSE), R², Spearman, ROC-AUC, accuracy,
Matthews correlation coefficient (MCC), F1, recall per class, per material and per structure |
| `test_predictions.csv` | `id`, `group_id`, `y_true` (class: 1 if ≥ −3), `log10_KH_true`, `log10_KH_pred` |

A material is the mean over the duplicate structures of one group. With 20 structures the metrics mean nothing; the
paper used the defaults (300 epochs, patience 30).

## Step 6. Evaluate and predict

Evaluate the model of Step 5 on its test set:

```bash
python scripts/predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
    --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
    --output results/train/example/test_pred.csv
```

Output: `test_pred.csv` (`id`, the model's prediction, `log10_KH_pred_mean`, `log10_KH_pred_std` (empty for one model),
`class`: `above` or `below` −3) and `test_pred_metrics.json` (the metrics of `results.json`).

Predict with the trained CMoNet of the paper (15 models: 5 splits × 3 seeds; no labels needed):

```bash
python scripts/predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv
```

Output: `results/predictions.csv`, one row per structure: the prediction of each of the 15 models, their mean and
standard deviation, and `class` (hydrophilic when the mean is −3 or higher):

```
id                    ...  log10_KH_pred_mean  log10_KH_pred_std  class
2016[Fe][hcb]2[ASR]1  ...              -4.968              0.414  hydrophobic
2017[Zn][sql]2[ASR]4  ...              -2.503              0.536  hydrophilic
```

The examples are part of the paper's data set, so these values check that the workflow runs, not the accuracy.

## Step 7. Your own MOFs

1. Put your CIFs with partial charges in one folder.
2. Prediction only: Step 2 with `--cif_dir <your folder>`, then the second command of Step 6.
3. Training: write a label CSV, then Steps 2–6 with your files.

## Other properties

The commands are the same for any property; only the target options change:

| Target | Options of `split_group.py` | Options of `tune.py` and `train.py` |
|---|---|---|
| Numeric property (plain regression, the default) | `--target_col <column>` (stratified by quantile bins) | `--target_col <column>` (epoch by validation MAE; add `--standardize_target` for values far from the order of 1) |
| Numeric property with a class boundary (the paper's setting) | `--target_col <column> --threshold <t>` | `--target_col <column> --threshold <t>` (epoch by validation ROC-AUC) |
| Class labels (two or more) | `--target_col <column>` | `--target_col <column> --task classification` |
| Two classes from a numeric property | `--target_col <column> --threshold <t>` | `--target_col <column> --task classification --threshold <t>` |

Regression: SmoothL1 loss; MAE, RMSE, R² and Spearman (plus classification metrics with `--threshold`).
`--standardize_target` trains on the standardized target and reports in the original unit.
Classification: cross-entropy with equally weighted classes; epoch by validation ROC-AUC (`--select_by f1` for macro
F1); `test_predictions.csv` holds one `prob_<class>` column per class. Each run keeps its task in `task.json`, which
`predict.py` reads.

## Runs of the paper

Download the inputs of the paper first (`bash download_data.sh --only inputs`; 2,674 structures). The command that
trained the model of split 1, seed 22 (`results/runs/regression/group/best_gcca_f0_s22`):

```bash
python paper/training/train_paper.py --run_name best_gcca_f0_s22 --seed 22 --fusion_type gcca \
    --params_json configs/regression/params_runs/group/best_gcca_fold0.json \
    --label_file data/labels.csv --target_file data/target.csv \
    --graph_dir data/inputs/graphs --grid_dir data/inputs/grids \
    --norm_stats_file data/norm_stats/norm_group/cv5_fold0.json \
    --split_file data/splits/split_group/cv5_folds/split_fold0.json \
    --group_file data/groups/groups.csv --result_dir results/runs/retrain
```

Splits 1–5 are `fold0`–`fold4`; the seeds are 22, 32, and 42. The settings of every stored run, including the
ablations (`--no_grid`, `--no_graph`, `--no_volume`, `--no_charge`, `--fusion_type gate` or `none`), are in its
`config.json` in `results/runs/`, and its parameter file is in `configs/regression/` (see `configs/README.md`).
The mask-grid runs of Table S12 use the parameters of w/o charge (GCCA, graph-conditioned cross-attention) with `--grid_mode mask` (and
`--patch_target full125` for the version with the 125-point patch target); the classifier versions of Table S6 were
trained with `paper/training/train_classifier.py` (settings in `configs/classification_vs_regression/`).
GPU operations are not deterministic, so a retrained run differs slightly from the stored one.

Hyperparameter search of the paper (Optuna, 100 trials per split):

```bash
python paper/training/tune_paper.py --fusion_type gcca --n_trials 100 --max_epochs 100 --patience 10 \
    --label_file data/labels.csv --target_file data/target.csv \
    --graph_dir data/inputs/graphs --grid_dir data/inputs/grids \
    --norm_stats_file data/norm_stats/norm_group/cv5_fold0.json \
    --split_file data/splits/split_group/cv5_folds/split_fold0.json \
    --group_file data/groups/groups.csv \
    --output tuning/gcca_fold0 --storage sqlite:///tuning/gcca_fold0.db
```

The same split with the scripts of Steps 4–6:

```bash
python scripts/train.py --run_name gcca_fold0 --label_file data/target.csv --target_col "K_H(mmol/g) Pa)" --log10 \
    --threshold -3 --target_name log10_KH \
    --split_file data/splits/split_group/cv5_folds/split_fold0.json \
    --group_file data/groups/groups.csv \
    --norm_stats_file data/norm_stats/norm_group/cv5_fold0.json \
    --graph_dir data/inputs/graphs --grid_dir data/inputs/grids
```

Paths are relative to the repository folder, which the scripts find from the marker file `.cmonet_root` (or from the
environment variable `CMONET_ROOT`). The benchmark models are trained with `benchmarks/wrappers/` (CGCNN, crystal graph convolutional neural network;
MOFormer; PMTransformer; random forest); PMTransformer was run in its own environment (`environment/conda_pmtransformer.yml`).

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
`cmonet/features/grid_builder.py` and `cmonet/features/grid_core.py`.

</details>

<details>
<summary><b><code>split_group.py</code></b>: training/validation/test split that keeps duplicate MOFs together</summary>

| Option | Default | Description |
|---|---|---|
| `--labels` | required | Label CSV. |
| `--target_col` | first column after the id | Target column; class labels or a numeric property. |
| `--threshold` | none | Stratify a numeric target by the classes ≥ / < threshold (paper: `-3`). |
| `--n_bins` | `5` | Numeric target without `--threshold`: stratify by quantile bins (fewer when a bin would hold fewer structures than `--n_folds`; `0`: no stratification). |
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
| `--target_col`, `--threshold`, `--n_bins` | first column after the id, none, `5` | Stratification, as in `split_group.py`. |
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
| `--target_col` | first column after the id (first numeric one for regression) | Target column. |
| `--task` | `regression` | `regression` of a numeric target or `classification` of class labels. |
| `--target_name` | the target column name | Prefix of the output columns `<name>_true`, `<name>_pred`. |
| `--log10` | off | Take log<sub>10</sub> of the target column (positive values; for example K<sub>H</sub>). |
| `--standardize_target` | off | Regression: learn (target − mean) / std of the training set; outputs are converted back to the original unit (stored in `task.json`). Use for targets far from the order of 1. |
| `--split_file` | required | `split.json` from `split_group.py` or `split_random.py`. |
| `--group_file` | none | CSV with `id` and `group_id` (`split_assignment.csv`). Without it every structure is its own group. |
| `--graph_dir`, `--grid_dir` | `data/graphs`, `data/grids` | Input folders. Structures without input files are skipped and reported. |
| `--norm_stats_file` | computed | Grid statistics of this split; by default computed from the training structures. |
| `--threshold` | none | Class boundary of a numeric target. Regression: classes for the unit weights, the classification metrics and the epoch selection (paper: `-3`, hydrophilic when log<sub>10</sub> K<sub>H</sub> ≥ −3). Classification: makes two classes from a numeric column. |

Model and training:

| Option | Default | Description |
|---|---|---|
| `--fusion_type` | `gcca` | Grid pooling: `gcca` (graph-conditioned cross-attention, final CMoNet), `gate` (graph-conditioned gate), `none` (mean pooling). |
| `--no_grid`, `--no_graph`, `--no_volume`, `--no_charge` | off | Ablations: remove the grid branch, the graph branch, the volume input, or the partial-charge embedding. |
| `--params_json` | paper, split 1 | `best_params.json` from `tune.py`, or a file in `configs/regression/params_runs/`. |
| `--batch_size` | from `--params_json` | Structures per batch. |
| `--max_epochs`, `--patience` | `300`, `30` | Epoch budget and early stopping. |
| `--select_by` | `auc` with classes, else `mae` | Epoch selection by a material-level validation metric: `auc` (ROC-AUC), `mae` (regression) or `f1` (macro F1). With one class in the validation set, `mae` (regression) or `f1` is used. |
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
| `--model_dir` | the 15 final CMoNet models | One or more run folders with `config.json` and `best.pt` (`train.py` output or `results/runs/...`), all of one task (`task.json`; the runs of the paper have none and predict log<sub>10</sub> K<sub>H</sub>). |
| `--ids` | every graph in `--graph_dir` | Structure ids to predict. |
| `--split_file` + `--subset` | none, `test` | Predict one subset of a split. |
| `--label_file`, `--target_col`, `--log10` | none | Evaluate against these targets; metrics go to `<output>_metrics.json`. |
| `--group_file` | none | Adds material-level metrics. |
| `--threshold` | that of the models | Regression: class boundary of the mean prediction (`class` column). |
| `--batch_size` | `8` | Structures per batch (speed and memory only). |
| `--device` | `cuda` if available | `cpu` or `cuda`. |

</details>

