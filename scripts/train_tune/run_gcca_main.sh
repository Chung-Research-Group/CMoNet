#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 28: GCCA main-model queue (tuning T8 + GCCA retraining), all GPUs without foreign processes.
REV=$CMONET_ROOT/not_released/revision; B=$CMONET_ROOT/not_released/revision/stageB; G=$CMONET_ROOT/configs/regression/gcca_main; Q=$CMONET_ROOT/logs/regression/gcca_main/queue_logs; PY=${CMONET_PY_YSH_CHARGE:-python}
mkdir -p $CMONET_ROOT/logs/regression/gcca_main/queue_logs; echo "0 1 2 3 4 5 6 7" > $CMONET_ROOT/configs/regression/gcca_main/gpus.txt
$PY $CMONET_ROOT/scripts/train_tune/gpu_queue3d.py $CMONET_ROOT/configs/regression/gcca_main/jobs.tsv $CMONET_ROOT/logs/regression/gcca_main/queue_logs --min_free_gb 10 --gpus_file $CMONET_ROOT/configs/regression/gcca_main/gpus.txt >> $CMONET_ROOT/configs/regression/gcca_main/queue.out 2>&1
e=$(grep -P '\tRUNNER_END\t' $CMONET_ROOT/logs/regression/gcca_main/queue_logs/manifest.tsv | tail -1)
if echo "$e" | grep -q 'ok$'; then date '+%F %T' > $CMONET_ROOT/configs/regression/gcca_main/GCCA_TRAIN_END; else echo "$e" > $CMONET_ROOT/configs/regression/gcca_main/GCCA_STOP_runner; fi
