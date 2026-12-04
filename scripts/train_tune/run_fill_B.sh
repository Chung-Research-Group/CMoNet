#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 25 step 1: fill every study to 100 COMPLETE (+ R28 on the filled best), one study per GPU.
REV=$CMONET_ROOT/not_released/revision; B=$CMONET_ROOT/not_released/revision/stageB; Q=$CMONET_ROOT/logs/regression/queue_logs_fill; PY=${CMONET_PY_YSH_CHARGE:-python}
mkdir -p $CMONET_ROOT/logs/regression/queue_logs_fill; echo "0 1 2 3 4 5 6 7" > $CMONET_ROOT/not_released/revision/stageB/gpus_fill.txt
$PY $CMONET_ROOT/scripts/train_tune/gpu_queue3d.py $CMONET_ROOT/configs/regression/jobs_fill_B.tsv $CMONET_ROOT/logs/regression/queue_logs_fill --min_free_gb 10 --gpus_file $CMONET_ROOT/not_released/revision/stageB/gpus_fill.txt >> $CMONET_ROOT/not_released/revision/stageB/queue_logs_fill.out 2>&1
e=$(grep -P '\tRUNNER_END\t' $CMONET_ROOT/logs/regression/queue_logs_fill/manifest.tsv | tail -1)
if echo "$e" | grep -q 'ok$'; then date '+%F %T' > $CMONET_ROOT/not_released/revision/stageB/FILL_END; else echo "$e" > $CMONET_ROOT/not_released/revision/stageB/FILL_STOP_runner; fi
