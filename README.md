<p align="center">
  <img src="assets/CMoNet_banner.png" alt="CMoNet: Charge-aware Multi-modal neural Network" width="100%">
</p>

# CMoNet

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c)

CMoNet (Charge-aware Multi-modal neural Network) predicts the Henry's constant of water, K<sub>H</sub> (mmol g⁻¹ Pa⁻¹), of a
metal–organic framework (MOF) from its crystal structure with partial atomic charges, and calls the MOF hydrophilic
when log<sub>10</sub> K<sub>H</sub> ≥ −3 and hydrophobic otherwise. It combines three inputs: a crystal graph whose atoms carry their
partial charges, the electrostatic potential and field computed from these charges (Ewald sum) on a 0.5 Å grid of the
pore space accessible to a 1.4 Å probe, and the unit-cell volume.

<p align="center">
  <img src="assets/CMoNet_architecture.png" alt="CMoNet architecture" width="85%">
</p>

**Try it without installing:** https://cmonet.streamlit.app (upload a Crystallographic Information File, CIF)

**What you can do**
- [Predict](#predict-your-mofs) the hydrophilicity class and log<sub>10</sub> K<sub>H</sub> of a MOF from its CIF with partial atomic
  charges (ensemble of 15 models)
- [Train](#train-on-your-own-data) CMoNet on another property of your own structures, with splits that keep duplicate
  structures of one MOF together
- [Reproduce](#reproduce-the-paper) every table and figure of the paper from the stored predictions

**Key results** (manuscript under review; values may change)

<p align="center">
  <img src="assets/CMoNet_key_results.png" alt="Test ROC-AUC of CMoNet and baselines" width="75%">
</p>

Test ROC-AUC (area under the ROC curve) per material (duplicate structures averaged), mean ± standard deviation over 5
grouped splits (3 seeds each).

**Scope:** trained on 2,674 CoRE MOF 2024 structures without open metal sites, with PACMAN charges. MOFs with open
metal sites or other charge schemes are outside the training data.

## Install

```bash
git clone https://github.com/Chung-Research-Group/CMoNet.git
cd CMoNet
conda env create -f environment/conda_cmonet.yml
conda activate cmonet
```

Or install PyTorch 2.6.0 and then `pip install -r requirements.txt`. A GPU is optional.

## Predict your MOFs

The input is a CIF in which every atom site carries a partial atomic charge (`_atom_site_charge`), for example assigned
by [PACMAN](https://github.com/mtap-research/PACMAN-charge).

```bash
python scripts/generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python scripts/generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
python scripts/predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv
```

`predict.py` runs the 15 trained models and writes `id`, one column per model, `log10_KH_pred_mean`,
`log10_KH_pred_std`, and `class`.

## Train on your own data

The same architecture can be trained on any property given per structure: **regression** of a numeric value, or
**classification** into two or more classes. Make the graphs and grids as above and add a label CSV with an id column
(`id`, `mof_id`, `coreid` or `name`, equal to the CIF name) and your property column. A structure CSV with MOFid and
metal types (or your own group column, `--group_col`) keeps duplicate structures of one MOF in the same set.

```bash
# split (stratified by the classes, or by quantile bins of a numeric property)
python scripts/split_group.py --labels my_labels.csv --target_col my_property --structures my_structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --outdir data/split

# regression of a numeric property
python scripts/train.py --run_name my_reg --label_file my_labels.csv --target_col my_property \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv

# classification of class labels (strings or integers)
python scripts/train.py --run_name my_cls --label_file my_labels.csv --target_col my_class --task classification \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv

# predict with the trained models (several run folders are averaged)
python scripts/predict.py --model_dir results/train/my_reg --graph_dir data/graphs --grid_dir data/grids \
    --output my_predictions.csv
```

| Task | Loss | Epoch selection (validation) | Output columns |
|---|---|---|---|
| regression (default) | SmoothL1 | MAE | `<name>_true`, `<name>_pred` |
| regression with `--threshold t` (the paper's setting) | SmoothL1 | ROC-AUC of the classes ≥ t / < t | as above, plus `y_true` |
| classification | cross-entropy, classes balanced | ROC-AUC (`--select_by f1`: macro F1) | `<name>_true`, `<name>_pred`, `prob_<class>` |

- Without `--threshold` the task is plain regression: no classes are made, and only MAE, RMSE, R² and Spearman are
  reported. `--threshold` is optional and was used in the paper to split log<sub>10</sub> K<sub>H</sub> of water
  into hydrophilic and hydrophobic.
- `<name>` is the target column name, or `--target_name`. `--log10` takes log<sub>10</sub> of a positive property.
- For a regression target far from the order of 1 (for example tens to hundreds), add `--standardize_target`: the
  model learns the target standardized with the mean and standard deviation of the training set, and every output
  (`test_predictions.csv`, `predict.py`) is converted back to the original unit. `--log10` is the alternative for a
  positive property spanning orders of magnitude.
- The model, hyperparameters (`--params_json`, or your own from `tune.py`) and training schedule are those of the
  final CMoNet. The paper setting is regression of log<sub>10</sub> K<sub>H</sub> with `--threshold -3`.
- Each run folder keeps its task in `task.json`, which `predict.py` reads.

Step-by-step guide on 20 example MOFs, hyperparameter tuning (`tune.py`), and all options:
[`examples/README.md`](examples/README.md).

## Reproduce the paper

```bash
bash paper/build.sh      # all figures and tables of the paper (CPU, a few minutes)
```

The figures and tables are built from the analysis outputs in `analysis/` and the data in `data/`; neither retraining
nor the release files are needed. `bash download_data.sh` fetches the large files (model inputs,
weights of all runs, tuning studies) from the GitHub release, with sha256 checks. Retraining
commands: [`examples/README.md`](examples/README.md#runs-of-the-paper); details: [`paper/README.md`](paper/README.md).

## Where to find what

| You want | Where |
|---|---|
| Step-by-step guide on 20 example MOFs, all script options, retraining commands | [`examples/README.md`](examples/README.md) |
| Which script makes each table and figure of the paper | [`paper/README.md`](paper/README.md) |
| Outputs of the analysis behind each result (one folder per topic, each with a README) | [`analysis/`](analysis/README.md) |
| Per structure: CoRE MOF 2024 id, label, K<sub>H</sub>, open-metal-site flag, MOFid, topology, duplicate group | `data/structures.csv` |
| Labels, splits, duplicate groups, grid statistics | [`data/`](data/README.md) |
| How the data set was built from CoRE MOF 2024 (checks, labels, groups, splits), with scripts | [`scripts/dataset/`](scripts/dataset/README.md) |
| Every run of the paper (settings, metrics, test predictions); weights of the final CMoNet | `results/runs/` |
| Command-line scripts (graphs, grids, splits, training, tuning, prediction) | `scripts/` |
| Model and feature code | `cmonet/` |
| Hyperparameters of every run; training and tuning scripts of the paper | [`configs/`](configs/README.md), `paper/training/` |
| Benchmark models (CGCNN, MOFormer, PMTransformer, random forest) | `benchmarks/` |
| Software environments and package versions | `environment/` |
| Large files on the GitHub release (inputs, other weights, tuning studies) and their checksums | `download_data.sh`, `data/release_manifest.tsv` |
| Web app source and how to run it locally | [`app/README.md`](app/README.md) |

## Citation

> S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic Framework Hydrophobicity
> through the Pore Electrostatic Potential. Submitted to *Journal of Chemical Information and Modeling*.

## Data and references

Structures, partial charges and Henry's constants: CoRE MOF 2024 (G. Zhao et al., *Matter* 2025,
[paper](https://doi.org/10.1016/j.matt.2025.102140), [data](https://zenodo.org/records/15055758), CC BY 4.0; the CIF
files are not included). Software used: PACMAN, CGCNN, MOFid, CrystalNets.jl and MOFClassifier (references in the paper).

## License

MIT (`LICENSE`). Parts adapted from CGCNN are listed in `THIRD_PARTY_NOTICES`.
