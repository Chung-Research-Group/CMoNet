#!/bin/bash
# Figures 1-4, Scheme 1 and TOC of the manuscript (final versions) with the scripts in paper/final_figures/scripts.
# Assembles a build folder (paper/_build_final/: scripts + figstyle.py, make_main.py + data/ from the stored figure data),
# recomputes the Figure 2b, 2c, 3b data with prefilter_curves.py, and writes the figures to paper/_build_final/figures/.
#   paper/build_final_figures.sh            (CPU only; python = $CMONET_PY_YSH_CHARGE or python)
set -euo pipefail
P=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); PY=${CMONET_PY_YSH_CHARGE:-python}
FD=$P/figures/figure_data; F=$P/final_figures; B=$P/_build_final
rm -rf "$B"; mkdir -p "$B/scripts" "$B/data/fig1" "$B/data/figure4" "$B/data/irmof1" "$B/figures" "$B/fd/FigureS2" "$B/fd/Figure2" "$B/Figure2_3"
cp "$F"/scripts/*.py "$B/scripts/"; cp "$P/figure_scripts/figstyle.py" "$P/figure_scripts/make_main.py" "$B/scripts/"
cp "$FD/Figure1/fig_data_slim.csv" "$FD/Figure1/split_assignment_new.csv" "$FD/FigureS2/umap_coordinates.csv" "$B/data/fig1/"
cp "$F/figure_data/Figure4/leakage_material.json" "$F/figure_data/Figure4/leakage_change_ci.csv" "$B/data/figure4/"
cp "$P/_cache/irmof1_grid.npz" "$P/_cache/irmof1_grid_fixed05.npz" "$B/data/irmof1/"
cp "$FD/Figure2/nested_per_run.csv" "$FD/Figure2/common_set_auc.csv" "$FD/Figure2/confusion_counts.csv" "$B/data/"
# Figure 2b, 2c, 3b data: s9_predictions.csv is stored as FigureS9 in figures/figure_data (FigureS2 in the PI layout)
cp "$FD/FigureS9/s9_predictions.csv" "$B/fd/FigureS2/"; cp "$FD/Figure2/nested_per_run.csv" "$B/fd/Figure2/"
cd "$B"
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
$PY -I scripts/prefilter_curves.py fd Figure2_3
cp Figure2_3/prefilter_curves_both.csv Figure2_3/charge_routes_split_auc.csv data/
for s in make_fig1 make_figs23 make_fig4 make_scheme make_toc; do echo "== $s"; $PY -I scripts/$s.py figures; done
ls -la figures
