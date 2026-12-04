#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 20 (R59-1): stage B regression tuning driver. gpu_queue3d on jobs_tune_B.tsv (queue_logs_tune/), usable GPUs
# from gpus_tune.txt (re-read every loop): GPU 6 only while stage A PMT runs (it needs GPUs 3+4 free together), then 3 4 6
# after stageA_regression/STAGEA_END (or a STAGEA_STOP_*). Free disk is checked before each start (< 10 GB -> STOP) and
# logged after each study (disk_log.tsv). RUNNER_END -> TUNE_END (or TUNE_STOP_<reason>).
REV=$CMONET_ROOT/not_released/revision; B=$CMONET_ROOT/not_released/revision/stageB; Q=$CMONET_ROOT/logs/regression/queue_logs_tune; A=$CMONET_ROOT/not_released/revision/stageA_regression
PY=${CMONET_PY_YSH_CHARGE:-python}
mkdir -p $CMONET_ROOT/logs/regression/queue_logs_tune $CMONET_ROOT/tuning/regression_studies; echo 6 > $CMONET_ROOT/not_released/revision/stageB/gpus_tune.txt
echo "$(date '+%F %T') tuning driver start"
( t=0; until [ -f $CMONET_ROOT/not_released/revision/stageA_regression/STAGEA_END ] || ls $CMONET_ROOT/not_released/revision/stageA_regression/STAGEA_STOP_* >/dev/null 2>&1; do sleep 60; t=$((t+1)); [ $t -ge 720 ] && break; done
  echo "3 4 6" > $CMONET_ROOT/not_released/revision/stageB/gpus_tune.txt; echo "$(date '+%F %T') GPUs 3 4 6 enabled (stage A: $(ls $CMONET_ROOT/not_released/revision/stageA_regression | grep -E 'STAGEA_(END|STOP)' | tr '\n' ' '))" ) &
$PY $CMONET_ROOT/scripts/train_tune/gpu_queue3d.py $CMONET_ROOT/configs/regression/jobs_tune_B.tsv $CMONET_ROOT/logs/regression/queue_logs_tune --min_free_gb 10 --gpus_file $CMONET_ROOT/not_released/revision/stageB/gpus_tune.txt >> $CMONET_ROOT/not_released/revision/stageB/queue_logs_tune.out 2>&1
e=$(grep -P '\tRUNNER_END\t' $CMONET_ROOT/logs/regression/queue_logs_tune/manifest.tsv | tail -1); echo "$e"
if echo "$e" | grep -q 'ok$'; then date '+%F %T' > $CMONET_ROOT/not_released/revision/stageB/TUNE_END; else echo "$e" > $CMONET_ROOT/not_released/revision/stageB/TUNE_STOP_runner; fi
