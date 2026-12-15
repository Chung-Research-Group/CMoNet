#!/usr/bin/env bash
# Run the analyses of the paper from the stored runs (results/runs/) and data (data/); CPU only.
# Usage: bash analysis/run_all.sh [--with-release]
#   --with-release also runs the steps that need the large files of the GitHub release (bash download_data.sh):
#   tuning summary (tuning studies), validation re-prediction (model inputs), PMTransformer parameter count (weights).
# Outputs go to analysis/<item>/ (or to $ANALYSIS_OUT/<item>/ if set). Steps that need other inputs (CIF files, RASPA3,
# PACMAN) are listed at the end and in the README of each folder.
set -euo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${CMONET_PY:-python}
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1
cd "$H"
run() { echo "== $1"; "$PY" -I "$@"; }
if [ "${1:-}" = "--with-release" ]; then
  run hyperparameter_tuning/tuning_summary.py
  run prefilter_gas/repredict_val.py
  run model_size/pmt_parameter_count.py
fi
run predictions/make_predictions.py          # long tables of test predictions (input of most steps below)
run main_comparison/compare_models.py        # Tables 1, 2, S12, S13; Figures 2-4, S5, S6, S8 (a few minutes)
run summary_tables/make_summary_tables.py    # all metrics; Tables S17, S22, S23
run leakage/lookup_pairs.py
run leakage/leakage.py                       # Figure 4 (bootstrap, several minutes)
run duplicate_label_effects/duplicate_labels.py
run evaluation_units/evaluation_units.py     # Table S4
run mixed_label_groups/mixed_excluded.py
run moformer_subset/moformer_subset.py
run moformer_unhandled_units/moformer_unhandled.py
run operating_point/operating_point.py
run shared_metal_linker/shared_metal_linker.py
run oms_lnysc/lnysc.py                       # Table S23
run pooling_selection/pooling_selection.py   # Table S3
run model_size/param_counts.py
run clipping/clipping.py
run descriptor_rf/rf_stats.py                # Table 1 random-forest rows
run classification_vs_regression/compare.py  # Table S6
run mask_grid/analyze.py                     # Table S12 mask-grid rows
run prefilter_gas/prefilter.py               # Table S20
run timing/summarize.py                      # Table S21
run prefilter_cost/prefilter_cost.py
run time_split_sizes/time_split_sizes.py
run time_split_control/analyze.py
run time_split_control/descriptive.py
run gemc_flags/gemc_flags.py
run reference_pressure/reference_pressure.py
run ewald_convergence/analyze.py             # Table S2 (from the stored grids in ewald_convergence/raw/)
echo "done. Not run here (other inputs): ewald_convergence/ewald_nmax.py and cell_widths.py (CIF files),"
echo "timing/time_steps.py, prep_widom.py, run_widom.py (CIF files, PACMAN, RASPA3), time_split_control/make_splits.py"
echo "(writes data/splits/time_split_control/)."
