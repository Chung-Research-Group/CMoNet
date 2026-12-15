# ewald_convergence

**Paper:** Table S2

Convergence of the real-space part of the Ewald sum used for the electrostatic grids. The potential and field were
computed on the 0.5 Å grid of four structures (accessible points only, as in `scripts/generate_grids.py`) with ±1 real
space image along each axis (the setting used for all grids) and with ±3 (and ±5 for the narrowest cell), and compared.
The four cells were chosen by their smallest perpendicular width: the narrowest cell, the 2nd percentile, the cell with
the 2nd-percentile lattice length, and the median.

Files:
- `ewald_nmax_comparison.csv`: per structure, pair of settings (`nmax_a`, `nmax_b`) and channel (`phi` in V; `Ex`, `Ey`,
  `Ez` in V/Å): maximum, mean and standard deviation of the difference, Pearson r, and the maximum difference in units
  of the training standard deviation of the channel (`max_abs_diff_in_train_std`, the value of Table S2;
  `max_abs_diff_in_train_std_final`: the same with the standard deviation of split 1 of the final data set)
- `cell_widths.csv`: lattice lengths and perpendicular widths (Å) of the unit cells from which the four were chosen
  (the structures of an earlier version of the data set that are in the final one)
- `raw/`: the grids of each structure and setting (`<id>_n<k>.npy`: 4 channels × accessible points) and the run times
- Code: `ewald_nmax.py` (grids), `analyze.py` (comparison), `cell_widths.py` (cell geometry)
