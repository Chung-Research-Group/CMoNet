#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# waits for the R37 regression queue (no GPU job of ours, load low), then runs the timing steps one after another
set -x
cd "$(dirname "$0")/.."
until [ "$(grep -cP '\tOK\t' ../../queue_logs_r37/manifest.tsv)" -ge 15 ] && ! pgrep -f "gpu_queue2.py jobs_queue_r37" >/dev/null; do sleep 60; done
uptime; nvidia-smi --query-compute-apps=pid --format=csv,noheader
E=${CMONET_PY_YSH_CHARGE:-python}
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 1 $HOME/miniconda3/envs/pacman/bin/python scripts/time_pacman.py $CMONET_ROOT/not_released/revision/R31_widom_work/pacman_out cpu > time_pacman_cpu.log 2>&1
OMP_NUM_THREADS=1 taskset -c 1 $E scripts/time_features.py > time_features.log 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 1 $E scripts/time_infer.py cpu > time_infer_cpu.log 2>&1
uptime
$E scripts/run_widom.py $CMONET_ROOT/not_released/revision/R31_widom_work/main 15 > widom.log 2>&1
uptime
