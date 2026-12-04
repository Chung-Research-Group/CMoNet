#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# instruction 31 item 5: grid then inference, one after another on core 3, with load/other-user snapshots
cd "$(dirname "$0")/.."; E=${CMONET_PY_YSH_CHARGE:-python}; L=5_timing/cpu_snapshots.txt
snap() { { echo "== $1 $(date '+%F %T')"; uptime; ps -eo user,pcpu,comm --sort=-pcpu --no-headers | awk '$2>5' ; } >> $L; }
snap start
CUDA_VISIBLE_DEVICES='' taskset -c 3 $E -B code/time_stageB.py grid > 5_timing/time_grid.log 2>&1; echo "grid rc $?" >> $L
snap after_grid
CUDA_VISIBLE_DEVICES='' taskset -c 3 $E -B code/time_stageB.py infer > 5_timing/time_infer.log 2>&1; echo "infer rc $?" >> $L
snap end
touch 5_timing/TIMING_END
