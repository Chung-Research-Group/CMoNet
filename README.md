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

**Key results** (manuscript under review; values may change)

<p align="center">
  <img src="assets/CMoNet_key_results.png" alt="Test ROC-AUC of CMoNet and baselines" width="75%">
</p>

Test ROC-AUC (area under the receiver operating characteristic curve) per material (duplicate structures averaged), mean ± standard deviation over 5
grouped splits (3 seeds each).

**Scope:** trained on 2,674 structures of the CoRE MOF 2024 database (Computation-Ready, Experimental MOFs) without open metal
sites, with partial charges from PACMAN (a machine-learning charge model). MOFs with open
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

The same architecture can learn any per-structure property, by regression or classification. Make the graphs and grids
as above and add a label CSV with an id column (the CIF name) and your property column.

```bash
python scripts/split_group.py --labels my_labels.csv --target_col my_property --structures my_structures.csv \
    --mofid_v1_col mofid-v1 --mofid_v2_col mofid-v2 --metal_col metal_types --outdir data/split
python scripts/train.py --run_name my_run --label_file my_labels.csv --target_col my_property \
    --split_file data/split/split.json --group_file data/split/split_assignment.csv
python scripts/predict.py --model_dir results/train/my_run --graph_dir data/graphs --grid_dir data/grids \
    --output my_predictions.csv
```

- Regression is the default (metrics: mean absolute error (MAE), root-mean-square error (RMSE), R², Spearman); add `--task classification` for class labels (ROC-AUC,
  accuracy, F1, Matthews correlation coefficient (MCC)). `--standardize_target` or `--log10` helps when the values are far from the order of 1.
- `split_group.py` keeps duplicate structures of one MOF in the same set (from the MOFid structure identifier, or your own `--group_col`).

All options, hyperparameter tuning, and a step-by-step guide on 20 example MOFs:
[`examples/README.md`](examples/README.md#other-properties).

## Where to find what

| Folder | Content |
|---|---|
| [`examples/`](examples/README.md) | Step-by-step guide on 20 example MOFs and all script options |
| `scripts/`, `cmonet/` | Command-line scripts (graphs, grids, splits, training, prediction) and model code |
| [`data/`](data/README.md) | Labels, splits, duplicate groups; how the data set was built: [`scripts/dataset/`](scripts/dataset/README.md) |
| `results/runs/`, [`configs/`](configs/README.md) | Every run of the paper (settings, metrics, test predictions) and its hyperparameters |
| [`analysis/`](analysis/README.md), [`paper/`](paper/README.md) | Analyses behind each result; scripts of every table and figure (`bash paper/build.sh`) |
| `benchmarks/`, [`environment/`](environment/README.md), [`app/`](app/README.md) | Benchmark models, package versions, web app |

Large files (model inputs, weights of all runs, tuning studies) are on the GitHub release: `bash download_data.sh`.

## Citation

> S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic Framework Hydrophobicity
> through the Pore Electrostatic Potential. Submitted to *Journal of Chemical Information and Modeling*.

## Data and references

Structures, partial charges and Henry's constants: CoRE MOF 2024 (G. Zhao et al., *Matter* 2025,
[paper](https://doi.org/10.1016/j.matt.2025.102140), [data](https://zenodo.org/records/15055758), CC BY 4.0; the CIF
files are not included). Software used: PACMAN, CGCNN (crystal graph convolutional neural network), MOFid, CrystalNets.jl and MOFClassifier (references in the paper).

## License

MIT (`LICENSE`). Parts adapted from CGCNN are listed in `THIRD_PARTY_NOTICES`.
