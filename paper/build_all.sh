#!/bin/bash
# Builds the manuscript figures (main + SI), tables and dataset numbers from the analysis outputs.
#   paper/build_all.sh [analysis_root] [out_dir]
#     analysis_root  default: analysis/ of this repository
#     out_dir        default: paper/ (overwrites paper/figures and paper/tables); for any other analysis root,
#                    paper/_partial_test/
# Writes <out>/figures/ (+ figure_data/), <out>/tables/, <out>/build_all.log.
# Work files go to <out>/_work/ (cleared each run); the UMAP embedding and the IRMOF-1 grid are cached in paper/_cache/.
# CPU only. Python: $CMONET_PY or python.
set -uo pipefail
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}
export CMONET_ROOT
H=$(cd "$(dirname "$0")" && pwd)
PY=${CMONET_PY:-python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
AR=$(cd "${1:-$CMONET_ROOT/analysis}" 2>/dev/null && pwd) || { echo "analysis root not found: ${1:-}"; exit 2; }
if [ "$AR" = "$(cd "$CMONET_ROOT/analysis" && pwd)" ]; then OUT=${2:-$H}; else OUT=${2:-$H/_partial_test}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
LOG=$OUT/build_all.log; : > "$LOG"; FAILED=()
echo "$(date '+%F %T') analysis root: $AR  out: $OUT" | tee -a "$LOG"
step() {   # step <name> <command...>
  local name=$1; shift
  echo "$(date '+%F %T') $name" | tee -a "$LOG"
  if "$@" >> "$OUT/_work/${name}_stdout.txt" 2>&1; then :; else
    echo "   FAILED (see _work/${name}_stdout.txt)" | tee -a "$LOG"; FAILED+=("$name"); fi
}
rm -rf "$OUT/_work"; mkdir -p "$OUT/_work" "$OUT/figures/figure_data" "$OUT/tables" "$H/_cache"
S=$H/scripts; FB=$OUT/_work/figbuild
# 1. figures
step prep_figures    $PY -I "$S/prep_figure_inputs.py" "$AR" "$FB" "$H/_cache"
step run_figures     bash -c "cd '$FB' && $PY -I '$S/run_figures.py' '$OUT/figures/figure_data'"
step collect_figures $PY -I "$S/collect_figures.py" "$FB" "$OUT/figures"
# 2. tables
rm -rf "$OUT/tables"; mkdir -p "$OUT/tables"
step tables          $PY -I "$S/make_tables.py" "$AR" "$OUT/tables"
# 3. dataset numbers
step dataset_numbers $PY -I "$S/dataset_numbers.py" "$OUT/tables/dataset_numbers.csv"
cp "$OUT/figures/figure_data/figure_status.csv" "$OUT/figure_status.csv" 2>/dev/null
echo "$(date '+%F %T') done; failed steps: ${#FAILED[@]} ${FAILED[*]:-}" | tee -a "$LOG"
echo "figure status:" | tee -a "$LOG"; cut -d, -f1,4 "$OUT/figure_status.csv" 2>/dev/null | tail -n +2 | tr '\n' ' ' | tee -a "$LOG"; echo | tee -a "$LOG"
[ ${#FAILED[@]} -eq 0 ]
