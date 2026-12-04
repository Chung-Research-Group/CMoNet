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
- an example for applying CMoNet to new structures (`examples/`).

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

## Repository layout

| Folder | Content |
|---|---|
| `cmonet/` | Model (graph encoder, grid encoder, mean, gate, and GCCA pooling), data loading, configuration, graph and grid generation (`features/`), path map |
| `scripts/` | `predict.py` (trained CMoNet on new structures); training and tuning (`train_tune/`), inputs and splits (`inputs_and_splits/`, `splits/`), duplicate grouping (`group_key/`), dataset preparation (`dataset_preparation/`) |
| `benchmarks/` | Wrappers for CGCNN, MOFormer, PMTransformer, and the descriptor random forest, and the benchmark model code |
| `analysis/` | One folder per part of the paper; each README names the table, figure, or sentence it produces |
| `paper/` | Builders of the tables and figures and their outputs (`paper/README.md`) |
| `configs/` | Hyperparameters of every run and job lists |
| `data/` | Structure table, labels and targets, grouped, ungrouped, deposition-year, and OMS splits, groups, grid standardization statistics |
| `results/runs/` | Every run: `config.json`, `results.json`, `test_predictions.csv`, `history.json`; `best.pt` of the final CMoNet (GCCA) runs (5 splits × 3 seeds) |
| `environment/` | Conda environments and package versions |
| `examples/` | Example structures and a step-by-step guide: inputs, prediction, retraining, own data |
| `assets/` | Banner and architecture figure of this README |

The CIF files are not included (they are available from the CoRE MOF 2024 database). The graph, grid, and benchmark
input files contain no atomic coordinates.

## Install

```bash
git clone https://github.com/Chung-Research-Group/CMoNet.git
cd CMoNet
conda env create -f environment/conda_ysh_charge.yml -n cmonet    # Python 3.11, PyTorch 2.6.0, CUDA 12.4
conda activate cmonet
export CMONET_ROOT=$(pwd)
```

PMTransformer was run in a separate environment (`environment/conda_ysh_pmt3.yml`; Python 3.11, PyTorch 2.2.2).

## Use CMoNet on new structures

The input is a CIF with a partial charge for every atom (`_atom_site_charge`). The paper used PACMAN charges
(https://github.com/mtap-research/PACMAN-charge).

```bash
export CMONET_ROOT=$(pwd)
python cmonet/features/generate_graphs.py --cif_dir examples/cifs --output_dir examples/graphs \
    --atom_init cmonet/features/atom_init.json
python cmonet/features/generate_grids_fixed05.py --cif_dir examples/cifs --out_dir examples/grids --workers 4 \
    --stats_csv examples/grid_stats.csv --failed_csv examples/grid_failed.csv
python scripts/predict.py --graph_dir examples/graphs --grid_dir examples/grids --out examples/predictions.csv
```

`predict.py` runs the 15 trained models of CMoNet (GCCA); each standardizes the grid with the statistics of its own
training set. The output lists the prediction of every model, their mean and standard deviation, and the class from
the mean. See `examples/README.md`.

## Reproduce the tables and figures

```bash
bash download_data.sh          # downloads the release files, checks their sha256, unpacks them in place
export CMONET_ROOT=$(pwd)
bash paper/build_all.sh        # SI figures and tables
bash paper/build_final_figures.sh   # Figures 1–4, Scheme 1, TOC graphic
```

The tables and figures are made from the stored predictions in `results/`; retraining is not needed. The commands and
configurations for training and tuning are in `scripts/train_tune/` and `configs/`.

## Paths

The scripts were run on one server where all files lived under one project folder. Paths in the code are written as
`legacy('<old location>')`; `cmonet/release_paths.py` maps them to this layout through `cmonet/path_map.tsv`.
`CMONET_ROOT` is this folder (found from the marker file `.cmonet_root`, or set as an environment variable). To run a
script with a specific Python, set `CMONET_PY_YSH_CHARGE` (main environment) and `CMONET_PY_YSH_PMT3` (PMTransformer).

## Data

Structures, partial atomic charges, Henry's constants of water, and OMS annotations are from the CoRE MOF 2024
database (https://zenodo.org/records/15055758).

## License

MIT (`LICENSE`). Parts adapted from CGCNN are listed in `THIRD_PARTY_NOTICES`.
