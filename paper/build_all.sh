#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Stage B deliverables (figures, tables, rev2 comparison) from one stage B analysis root. CPU only.
#   build_all.sh [analysis_root] [out_dir]
#     analysis_root  default: revision/stageB/analysis_gcca (instruction 28, GCCA main model; needs stageB/gcca_main/ANALYSIS_GCCA_END, FORCE=1 to override)
#     out_dir        default: stageB_final_gcca/ for the final root, stageB_final_gcca/_partial_test/ for any other root
#   Writes <out>/figures/ (+ figure_data/, compare/), <out>/tables/, <out>/rev2_comparison/, <out>/build_all.log.
#   Work files: <out>/_work/ (figbuild, cleared each run). Cache (UMAP, IRMOF-1 grid; independent of the runs): stageB_final/_cache/.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); REV=$CMONET_ROOT/not_released/revision; SB=$CMONET_ROOT/not_released/revision/stageB
PY=${CMONET_PY_YSH_CHARGE:-python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
AR=$(cd "${1:-$CMONET_ROOT/analysis}" 2>/dev/null && pwd) || { echo "analysis root not found: ${1:-}"; exit 2; }
if [ "$AR" = "$(cd $CMONET_ROOT/analysis && pwd)" ]; then
  :  # [release] the check for the analysis end marker is removed
  OUT=${2:-$H}
else
  OUT=${2:-$H/_partial_test}
fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
FREE=$(df -BG --output=avail "$H" | tail -1 | tr -dc 0-9)
[ "$FREE" -gt 10 ] || { echo "free disk ${FREE} GB <= 10 GB: not started"; exit 1; }
LOG=$OUT/build_all.log; : > "$LOG"; FAILED=()
echo "$(date '+%F %T') analysis root: $AR  out: $OUT  free disk: ${FREE} GB" | tee -a "$LOG"
step() {   # step <name> <command...>
  local name=$1; shift
  echo "$(date '+%F %T') $name" | tee -a "$LOG"
  if "$@" >> "$OUT/_work/${name}_stdout.txt" 2>&1; then :; else
    echo "   FAILED (see _work/${name}_stdout.txt)" | tee -a "$LOG"; FAILED+=("$name"); fi
}
rm -rf "$OUT/_work"; mkdir -p "$OUT/_work" "$OUT/figures/figure_data" "$OUT/tables" "$H/_cache"
S=$H/scripts; FB=$OUT/_work/figbuild
# 1. figures
step prep_figbuild   $PY -I "$S/prep_figbuild_B.py" "$AR" "$FB" "$H/_cache"
step run_figures     bash -c "cd '$FB' && $PY -I '$S/run_figs_B.py' '$OUT/figures/figure_data'"
step collect_figures $PY -I "$S/collect_figs_B.py" "$FB" "$OUT/figures"
# 2. tables
rm -rf "$OUT/tables"; mkdir -p "$OUT/tables"
step tables          $PY -I "$S/make_tables_B.py" "$AR" "$CMONET_ROOT/not_released/revision/stageB" "$OUT/tables" "$H/_rev2_src"
# 3. dataset numbers ([release] the comparison with the earlier manuscript version is not included)
step dataset_numbers $PY -I "$S/dataset_numbers_B.py" "$OUT/tables/dataset_numbers.csv"
cp "$OUT/figures/figure_data/figure_status.csv" "$OUT/figure_status.csv" 2>/dev/null
echo "$(date '+%F %T') done; failed steps: ${#FAILED[@]} ${FAILED[*]:-}" | tee -a "$LOG"
echo "figure status:" | tee -a "$LOG"; cut -d, -f1,4 "$OUT/figure_status.csv" 2>/dev/null | tail -n +2 | tr '\n' ' ' | tee -a "$LOG"; echo | tee -a "$LOG"
[ ${#FAILED[@]} -eq 0 ]
