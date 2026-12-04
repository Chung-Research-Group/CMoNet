#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# runs the grids in parallel (one process each), CPU only
cd "$(dirname "$0")"
PY=${CMONET_PY_YSH_CHARGE:-python}
for m in '2022[Ce][nan]3[ASR]1' '2014[Cd][svg]3[ASR]1' '2022[Zn][nan]3[ASR]16' '2012[Co][sqp]3[ASR]1'; do
  for meth in old new; do
    if [ "$m" = '2022[Ce][nan]3[ASR]1' ]; then K="1 3 5"; else K="1 3"; fi
    $PY ewald_nmax.py "$m" $meth $K > ../raw/log_${meth}_${m//[\[\]]/_}.txt 2>&1 &
  done
done
wait
