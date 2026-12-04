# Figures 1–4, Scheme 1, and the TOC graphic

Run `bash paper/build_final_figures.sh` from the repository root. It copies the scripts and their inputs into
`paper/_build_final/`, recomputes the data of Figures 2b, 2c, and 3b with `prefilter_curves.py`, and writes the figures
to `paper/_build_final/figures/`.

| Script | Figure | Inputs |
|---|---|---|
| `scripts/make_fig1.py` | Figure 1 | `paper/figures/figure_data/Figure1/`, UMAP coordinates in `paper/figures/figure_data/FigureS2/` |
| `scripts/prefilter_curves.py` | data of Figures 2b, 2c, 3b | test predictions (`paper/figures/figure_data/FigureS9/s9_predictions.csv`), `Figure2/nested_per_run.csv` |
| `scripts/make_figs23.py` | Figures 2 and 3 | `paper/figures/figure_data/Figure2/`, `figure_data/Figure2_3/` |
| `scripts/make_fig4.py` | Figure 4 | `figure_data/Figure4/` (from `analysis/leakage`) |
| `scripts/make_scheme.py`, `scripts/cmonet_art.py` | Scheme 1 | IRMOF-1 grids in `paper/_cache/` |
| `scripts/make_toc.py`, `scripts/cmonet_art.py` | TOC graphic | IRMOF-1 grids in `paper/_cache/` |

`figure_data/TableS12_recomputed.csv` holds the values of Table S12, computed from the test predictions averaged per
evaluation unit (split-average differences, corrected t-test, hierarchical bootstrap with 2,000 resamples, seed 0).

The figures in the submitted manuscript were restyled (fonts and colors), and Scheme 1a and the TOC graphic were
rendered separately; these scripts reproduce the content and data of the figures, not their final styling.
