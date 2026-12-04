# Example

Twenty MOFs from the literature-SI subset of the CoRE MOF 2024 database (https://zenodo.org/records/15055758). The
CIFs contain PACMAN partial charges (`_atom_site_charge`).

| File | Content |
|---|---|
| `cifs/` | 20 CIFs |
| `structures.csv` | `id`, `refcode`, `mofid-v1`, `mofid-v2`, `metal_types`, `natoms`, `source` |
| `labels_regression.csv` | `id`, `log_KH` (log10 of the Henry's constant of water, mmol g⁻¹ Pa⁻¹, from the database) |

## Predict with the trained CMoNet

From the repository root:

```bash
export CMONET_ROOT=$(pwd)
python cmonet/features/generate_graphs.py --cif_dir examples/cifs --output_dir examples/graphs \
    --atom_init cmonet/features/atom_init.json
python cmonet/features/generate_grids_fixed05.py --cif_dir examples/cifs --out_dir examples/grids --workers 4 \
    --stats_csv examples/grid_stats.csv --failed_csv examples/grid_failed.csv
python scripts/predict.py --graph_dir examples/graphs --grid_dir examples/grids --out examples/predictions.csv
```

`predictions.csv` has one row per structure: the prediction of each of the 15 trained models (5 splits × 3 seeds),
their mean (`log10_KH_pred_mean`) and standard deviation, and the class from the mean (hydrophilic when ≥ −3).

These 20 structures belong to the dataset of the paper, so each was in the training set of most of the 15 models; the
mean prediction is therefore not a test of accuracy. For each structure, the prediction of the three models whose test
set contained it agrees with the stored value in `results/runs/regression/group/best_gcca_f*_s*/test_predictions.csv`
to within 1e-3, which checks that the graph, grid, and prediction steps reproduce the paper.

The graph and grid steps take a few seconds for these structures on four CPU cores; prediction runs on a CPU.
