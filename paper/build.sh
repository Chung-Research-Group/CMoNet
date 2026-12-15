#!/bin/bash
# Rebuild all figures and tables of the paper from the analysis outputs and the data of this repository.
#   bash paper/build.sh            (CPU only, a few minutes; python = $CMONET_PY or python)
# Writes paper/figures/ (Figures 1-4, Scheme 1, TOC graphic, Figures S1-S8), paper/figure_data/ (the input files of each
# figure), paper/tables/ (Tables 1, 2, S10-S13, S15 and dataset_numbers.csv). The build folder paper/_build/ is
# recreated on every run; the UMAP coordinates and the IRMOF-1 grid are cached in paper/_cache/.
set -euo pipefail
P=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(dirname "$P"); PY=${CMONET_PY:-python}
export CMONET_ROOT=$ROOT CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
export SOURCE_DATE_EPOCH=1765000000   # fixed creation date in the PDFs: a rebuild gives identical files
B=$P/_build
echo "== inputs";  $PY -I "$P/scripts/prepare_inputs.py" "$ROOT/analysis" "$B" "$P/_cache"
echo "== figures"; $PY -I "$P/scripts/make_figures.py" "$B" "$P"
echo "== tables";  rm -rf "$P/tables"; $PY -I "$P/scripts/make_tables.py" "$ROOT/analysis" "$P/tables"
echo "== data set numbers"; $PY -I "$P/scripts/dataset_numbers.py" "$P/tables/dataset_numbers.csv" > /dev/null
echo "done"
