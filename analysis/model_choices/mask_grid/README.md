# mask_grid

**Paper:** Table S12 (rows "Grid with the accessibility mask only"), Section 3.3

The mask grid is the variant w/o charge with the four channels of the grid replaced by the accessibility mask (1 at
accessible points, 0 elsewhere), trained with the hyperparameters of w/o charge. It keeps the pore shape that the grid
encodes but no electrostatics. Two versions differ in the auxiliary target of the grid patches: the mean of each patch
over its accessible points ("Mask-only grid", always 1), or over all of its 125 points ("all points"). Runs:
`results/runs/mask_grid/` and `results/runs/mask_grid_all_points/`.

Files:
- `per_run.csv`: metrics of every run of the two mask grids, w/o charge (GCCA, graph-conditioned cross-attention) and Graph only w/o charge (split 1 to 5)
- `summary.csv`: mean (standard deviation, SD) over the five split averages (`summary` rows) and the pairwise comparisons (`comparison`
  rows: mean difference, splits in which the first model is higher, p-value of the corrected resampled t-test,
  hierarchical bootstrap 95% interval `boot_ci95`, interval of the corrected t-test `nb_ci95`, difference per split)
- `table_s12_rows.csv`: the comparisons in the layout of Table S12

Code: `analyze.py`.
