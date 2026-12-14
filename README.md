<p align="center">
  <img src="assets/CMoNet_banner.png" alt="CMoNet: Charge-aware Multi-modal neural Network" width="100%">
</p>

# CMoNet

[![Web app](https://img.shields.io/badge/web%20app-cmonet.streamlit.app-2563eb)](https://cmonet.streamlit.app)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c)

CMoNet (Charge-aware Multi-modal neural Network) predicts whether a metal–organic framework (MOF) is hydrophilic or
hydrophobic from its partial atomic charges. It reads a charged crystal graph and the electrostatic potential in the
pores and predicts log10 K_H of water (mmol g⁻¹ Pa⁻¹); a MOF is called hydrophilic when log10 K_H ≥ −3.

**Try it without installing:** https://cmonet.streamlit.app (upload a CIF)

**What you can do**
- Predict hydrophilic / hydrophobic and log10 K_H for any MOF CIF with partial charges (15-model ensemble)
- Train CMoNet on your own labels, with duplicate-aware (grouped) splits
- Reproduce every table and figure of the paper from the stored results

**Key results**: test ROC-AUC per material (duplicate structures averaged), mean over 5 grouped splits × 3 seeds;
manuscript under review, values may change

| Model | ROC-AUC |
|---|---|
| **CMoNet (GCCA)** | **0.88** |
| PMTransformer | 0.84 |
| CGCNN | 0.84 |
| Descriptor RF | 0.79 |
| MOFormer | 0.75 |

Without the pore-potential grid, CMoNet falls to 0.85.

**Scope:** trained on 2,674 CoRE MOF 2024 structures without open metal sites, with PACMAN charges. MOFs with open
metal sites or other charge schemes are outside the training data.

## Install

```bash
git clone https://github.com/Chung-Research-Group/CMoNet.git
cd CMoNet
conda env create -f environment/conda_ysh_charge.yml -n cmonet   # Python 3.11, PyTorch 2.6.0
conda activate cmonet
```

Or install PyTorch 2.6.0 and then `pip install -r requirements.txt`. A GPU is optional.

## Predict your MOFs

The input is a CIF with a partial charge for every atom (`_atom_site_charge`), for example from
[PACMAN](https://github.com/mtap-research/PACMAN-charge).

```bash
python generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
python generate_grids.py  --cif_dir examples/cifs --output_dir data/grids --workers 4
python predict.py --graph_dir data/graphs --grid_dir data/grids --output results/predictions.csv
```

`predict.py` runs the 15 trained models of the paper (5 splits × 3 seeds) and writes each prediction, their mean and
standard deviation, and the class. Output columns: `id`, one column per model, `log10_KH_pred_mean`, `log10_KH_pred_std`, `class`.

**Training on your own data** (splitting, tuning, training, evaluation) and all script options:
[`examples/README.md`](examples/README.md).

## How it works

<p align="center">
  <img src="assets/CMoNet_architecture.png" alt="CMoNet architecture" width="85%">
</p>

Each MOF enters as a charged crystal graph, a grid of the electrostatic potential and field in the accessible pores, and
the unit cell volume; graph-conditioned cross-attention (GCCA) pools the grid, and the fused embedding gives log10 K_H.

## Reproduce the paper

```bash
bash download_data.sh               # release files (inputs, weights, tuning, logs); sha256 checked
export CMONET_ROOT=$(pwd)
bash paper/build_all.sh             # SI figures and tables
bash paper/build_final_figures.sh   # main figures
```

The figures and tables are built from the stored predictions in `results/`; retraining is not needed. Retraining
commands: [`examples/README.md`](examples/README.md#runs-of-the-paper); details: [`paper/README.md`](paper/README.md).

| Folder | Content |
|---|---|
| `cmonet/` | Model, data loading, graph and grid generation |
| `data/` | Structure table (`structures.csv`), labels, splits, duplicate groups |
| `results/runs/` | Every run of the paper; weights of the final CMoNet |
| `configs/`, `scripts/` | Hyperparameters and job lists; training and tuning scripts of the paper |
| `analysis/`, `paper/` | Analyses and the builders of every table and figure |
| `benchmarks/` | CGCNN, MOFormer, PMTransformer, and random-forest baselines |
| `app/` | Source of the web app |

## Citation

> S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic Framework Hydrophobicity
> through the Pore Electrostatic Potential. Submitted to *Journal of Chemical Information and Modeling*.

## Data and references

Structures, partial charges, and Henry's constants are from CoRE MOF 2024 (G. Zhao et al., *Matter* 2025,
[paper](https://doi.org/10.1016/j.matt.2025.102140), [data](https://zenodo.org/records/15055758), CC BY 4.0). The CIF
files are not included. Charges: PACMAN (G. Zhao and Y. G. Chung, *J. Chem. Theory Comput.* 2024,
[paper](https://doi.org/10.1021/acs.jctc.4c00434)). Graph encoder: CGCNN (T. Xie and J. C. Grossman, *Phys. Rev.
Lett.* 2018, [paper](https://doi.org/10.1103/PhysRevLett.120.145301)). Grouping: MOFid (B. J. Bucior et al., *Cryst.
Growth Des.* 2019, [paper](https://doi.org/10.1021/acs.cgd.9b01050)).

## License

MIT (`LICENSE`). Parts adapted from CGCNN are listed in `THIRD_PARTY_NOTICES`.
