<p align="center">
  <img src="assets/CMoNet_banner.png" alt="CMoNet: Charge-aware Multi-modal neural Network" width="100%">
</p>

# CMoNet

Charge-aware Multi-modal neural Network (CMoNet) for the water affinity of metal–organic frameworks (MOFs).

CMoNet receives the partial atomic charges of a MOF in two forms: as features of a crystal graph, and as the
electrostatic potential and field on a 0.5 Å grid of the accessible pore space. Together with the unit cell volume,
it predicts log10 of the Henry's constant of water, K_H (mmol g⁻¹ Pa⁻¹), and classifies a MOF as hydrophilic when the
predicted log10 K_H is −3 or higher.

This repository accompanies

> S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic Framework Hydrophobicity
> through the Pore Electrostatic Potential. Submitted to *Journal of Chemical Information and Modeling*.

It provides

- the code for constructing the charged crystal graphs, generating the electrostatic grids, splitting the data,
  and training, tuning, and evaluating CMoNet, with the trained model weights;
- for each structure, the CoRE MOF 2024 identifier, label, Henry's constant, OMS flag, results of the four CR
  checks, MOFid, CrystalNets topology, and duplicate-group assignment (`data/structures.csv`);
- the grouped and ungrouped splits, the run configurations, the test predictions of every run, and the scripts
  that produce every table and figure of the paper (see `paper/README.md`);
- the wrappers used to run the benchmark models (CGCNN, MOFormer, PMTransformer) and the descriptor random forest;
- the software dependencies and their versions (`environment/`);
- scripts for applying CMoNet to new data: input generation, splitting, training, tuning, and prediction (this page
  and `examples/`).

Large files (graph and grid inputs, the weights of the other runs, tuning studies, training logs) are attached to
the GitHub release and are downloaded with `download_data.sh`.

## Architecture

<p align="center">
  <img src="assets/CMoNet_architecture.png" alt="CMoNet architecture" width="90%">
</p>

Each MOF enters as three inputs: a crystal graph whose atoms carry their partial charges, a four-channel grid of the
electrostatic potential and field at the accessible points of the pore, and the unit cell volume. The graph encoder
gives the graph embedding; the grid encoder turns each 5 × 5 × 5 patch with an accessible point into a token, and the
tokens are pooled into the grid embedding by mean pooling, a graph-conditioned gate, or graph-conditioned
cross-attention (GCCA, the main model). The graph, grid, and volume embeddings are concatenated, passed through a fusion
MLP, and mapped by a regression head to log10 K_H. The figure is Scheme 1 of the paper.

## Install

```bash
git clone https://github.com/Chung-Research-Group/CMoNet.git
cd CMoNet
conda env create -f environment/conda_ysh_charge.yml -n cmonet    # environment of the paper: Python 3.11, PyTorch 2.6.0, CUDA 12.4
conda activate cmonet
```

Or install PyTorch 2.6.0 for your CUDA version (https://pytorch.org/get-started/locally/) and then
`pip install -r requirements.txt`. A GPU is optional; the examples run on a CPU. All commands run from the repository
folder.

## Input data

| File | Required columns / content | Used by |
|---|---|---|
| CIF files, one per structure (`<id>.cif`) | Atom sites with a partial charge for every site in `_atom_site_charge` | `generate_graphs.py`, `generate_grids.py` |
| Label CSV | An id column (`id`, `mof_id`, `coreid` or `name`) and a column with log10 K_H (mmol g⁻¹ Pa⁻¹); with `--log10`, a column with K_H | `split_*.py`, `train.py`, `tune.py`, `predict.py` |
| Structure CSV (optional) | `id` and the grouping columns below | `split_group.py` |

Ids must equal the CIF file names without `.cif`. A structure is hydrophilic when log10 K_H ≥ −3 (`--threshold`).

**Partial charges.** CMoNet needs a charge for every atom. A CIF without `_atom_site_charge` makes
`generate_graphs.py` and `generate_grids.py` stop with an error. Assign charges first, for example with PACMAN
(https://github.com/mtap-research/PACMAN-charge), which writes `_atom_site_charge`. The paper used PACMAN charges.

**Groups (optional).** Near-duplicate structures (same metal, linkers, and topology) should not be split across the
training and test sets. `split_group.py` accepts one of:

| Option | Meaning |
|---|---|
| `--group_col` | Column of the structure CSV with an existing group id (for the paper's groups, `group_id` of `data/groups/groups_2676/split_assignment_new.csv`) |
| `--mofid_v1_col` / `--mofid_v2_col` + `--metal_col` | MOFid-v1 / v2 strings and the metal types; groups are built from the metal, the linkers, and the MOFid topology |
| none of the above | Every structure is its own group, which is a random split |

**Folder structure** used by the commands below (every path can be changed with an option):

```
data/graphs/       <id>.npz          from generate_graphs.py
data/grids/        <id>.npz          from generate_grids.py
data/split/        split.json, split_assignment.csv
labels.csv         your label file
```

`examples/` has 20 CoRE MOF 2024 structures with log10 K_H and a step-by-step guide (`examples/README.md`).

## Graphs and grids

```bash
python generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
```

Graph: 12 nearest neighbours within 8 Å, Gaussian expansion of the distance with a 0.2 Å step (41 features), 92 atom
features, the partial charge of each atom, and the unit cell volume. Grid: potential and field `[phi, E_x, E_y, E_z]`
from the framework charges by Ewald summation (α = 0.25 Å⁻¹) on a 0.5 Å grid; values are kept at the accessible points
(farther than the atomic radius + 1.4 Å from every framework atom) and the file holds the accessibility mask. The
values are raw; training standardizes them with the statistics of the training structures. `data/grids_stats.csv`
lists the grid size, the number of accessible points, and the time of each structure; `data/grids_failed.csv` lists
failures. The time per structure grows with the cell size, so use `--workers` for large sets.

## Split

Group split (stratified by class; `--n_folds` folds, one validation fold, one test fold, the rest training):

```bash
python split_group.py --labels examples/labels_regression.csv --structures examples/structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --n_folds 5 --outdir data/split
```

Outputs: `split.json`, `split_assignment.csv` (`id`, `group_id`, `split`), `duplicate_groups.csv`, `split_log.txt`.

Random split without grouping:

```bash
python split_random.py --labels examples/labels_regression.csv --outdir data/split_random
```

`--val_frac` and `--test_frac` set the sizes (default 0.1 each).

## Training

```bash
python train.py --run_name example --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

The defaults are those of the final CMoNet: GCCA pooling, the hyperparameters of split 1 of the paper
(`configs/regression/params_exp2/group/best_gcca_fold0.json`), a SmoothL1 loss on log10 K_H weighted by the inverse
size of each (group, class) unit, the patch auxiliary loss, up to 300 epochs with patience 30, and the epoch chosen by
the material-level validation ROC-AUC (a material is the mean over the structures of one group and class). The grid
statistics are computed from the training structures of the split and saved with the run.

Outputs in `results/train/<run_name>/`: `best.pt`, `config.json`, `norm_stats.json`, `history.json`, `results.json`
(test MAE, RMSE, R², Spearman, ROC-AUC, accuracy, MCC, recall at the structure and material levels), and
`test_predictions.csv`.

Ablations: `--fusion_type gate` or `none` (mean pooling), `--no_grid`, `--no_graph`, `--no_volume`, `--no_charge`.

## Hyperparameter tuning

```bash
python tune.py --output results/tune --n_trials 100 --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv

python train.py --run_name tuned --params_json results/tune/best_params.json --label_file examples/labels_regression.csv \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
```

`tune.py` runs the search of the paper: Optuna (TPE sampler, seed 42), up to 100 epochs with patience 10 per trial,
and the best material-level validation ROC-AUC as the objective; the test set is not used. The search space is
`SEARCH_SPACE` in `tune.py`. Outputs: `best_params.json` and `all_trials.csv`.

## Evaluation and prediction

The 15 trained CMoNet (GCCA) models of the paper (5 splits × 3 seeds) are in
`results/runs/regression/group/best_gcca_f*_s*/` and are used by default:

```bash
# new structures with the trained CMoNet
python predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv

# a model trained with train.py, on the test set of its split, with evaluation
python predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
    --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
    --output results/train/example/test_pred.csv
```

Each model standardizes the grid with the statistics of its own training set. The output CSV has the prediction of
every model, their mean (`log10_KH_pred_mean`) and standard deviation, and the class from the mean. With
`--label_file`, metrics are printed and written to `<output>_metrics.json`; `--group_file` adds the material-level
metrics. The 20 example structures belong to the dataset of the paper, so most of the 15 models were trained on them
and metrics on them are not an independent test.

## Quick start

Runs on the examples in a few minutes on a CPU.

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

With 20 structures the metrics of the trained model are not meaningful; the example shows the workflow.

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

## Reproduce the paper

| Folder | Content |
|---|---|
| `cmonet/` | Model (graph encoder, grid encoder, mean, gate, and GCCA pooling), data loading, configuration, graph and grid generation (`features/`), training engine of the scripts above (`engine.py`), path map |
| `scripts/` | Scripts of the paper: training and tuning (`train_tune/`), inputs and splits (`inputs_and_splits/`, `splits/`), duplicate grouping (`group_key/`), dataset preparation (`dataset_preparation/`) |
| `benchmarks/` | Wrappers for CGCNN, MOFormer, PMTransformer, and the descriptor random forest, and the benchmark model code |
| `analysis/` | One folder per part of the paper; each README names the table, figure, or sentence it produces |
| `paper/` | Builders of the tables and figures and their outputs (`paper/README.md`) |
| `configs/` | Hyperparameters of every run and job lists |
| `data/` | Structure table, labels and targets, grouped, ungrouped, deposition-year, and OMS splits, groups, grid standardization statistics |
| `results/runs/` | Every run: `config.json`, `results.json`, `test_predictions.csv`, `history.json`; `best.pt` of the final CMoNet (GCCA) runs (5 splits × 3 seeds) |
| `environment/` | Conda environments and package versions |
| `examples/` | Example structures and a step-by-step guide |
| `assets/` | Banner and architecture figure of this README |

The CIF files are not included (they are available from the CoRE MOF 2024 database). The graph, grid, and benchmark
input files contain no atomic coordinates.

```bash
bash download_data.sh               # release files: inputs, weights of the other runs, tuning, logs; sha256 checked
export CMONET_ROOT=$(pwd)
bash paper/build_all.sh             # SI figures and tables
bash paper/build_final_figures.sh   # Figures 1–4, Scheme 1, TOC graphic
```

The tables and figures are made from the stored predictions in `results/`; retraining is not needed. Retraining a run of
the paper (here split 1, seed 22) uses the paper's script with the stored inputs, split, groups, and grid statistics:

```bash
bash download_data.sh --only inputs
python scripts/train_tune/train_reg_B.py --run_name best_gcca_f0_s22 --seed 22 --fusion_type gcca \
    --params_json configs/regression/params_exp2/group/best_gcca_fold0.json \
    --label_file data/labels_v3.csv --target_file data/target_v3.csv \
    --graph_dir data/inputs/graphs_v3_all --grid_dir data/inputs/grids_v3_all --grid_format fixed05 \
    --norm_stats_file data/norm_stats/norm_v2keep_cn/cv5_fold0.json \
    --split_file data/splits/split_v2keep_cn/cv5_folds/split_fold0.json \
    --group_file data/groups/groups_2676/split_assignment_new.csv --result_dir results/runs/retrain
```

The commands of every run, including the ablations and benchmarks, are in the job lists in `configs/`
(see `examples/README.md`, section 5). PMTransformer was run in a separate environment
(`environment/conda_ysh_pmt3.yml`; Python 3.11, PyTorch 2.2.2).

**Paths.** The paper's scripts were run on one server where all files lived under one project folder. Paths in their
code are written as `legacy('<old location>')`; `cmonet/release_paths.py` maps them to this layout through
`cmonet/path_map.tsv`. `CMONET_ROOT` is this folder (found from the marker file `.cmonet_root`, or set as an
environment variable). To run a script with a specific Python, set `CMONET_PY_YSH_CHARGE` (main environment) and
`CMONET_PY_YSH_PMT3` (PMTransformer).

## Data

Structures, partial atomic charges, Henry's constants of water, and OMS annotations are from the CoRE MOF 2024
database (https://zenodo.org/records/15055758).

## References

- CGCNN (graph encoder, `atom_init.json`): T. Xie and J. C. Grossman, Phys. Rev. Lett. 2018, 120, 145301. https://doi.org/10.1103/PhysRevLett.120.145301
- CoRE MOF 2024 (examples and paper dataset): G. Zhao et al., Matter 2025, 8, 102140. https://doi.org/10.1016/j.matt.2025.102140
- PACMAN (partial charges): G. Zhao and Y. G. Chung, J. Chem. Theory Comput. 2024, 20, 5368-5380. https://doi.org/10.1021/acs.jctc.4c00434
- MOFid (grouping in `split_group.py`): B. J. Bucior et al., Cryst. Growth Des. 2019, 19, 6682-6697. https://doi.org/10.1021/acs.cgd.9b01050

## License

MIT (`LICENSE`). Parts adapted from CGCNN are listed in `THIRD_PARTY_NOTICES`.
