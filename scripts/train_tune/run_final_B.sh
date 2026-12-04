#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 24: stage B retraining driver. gpu_queue3d on jobs_B_final.tsv (queue_logs_final/), GPUs from gpus_final.txt
# (foreign GPUs are skipped by the queue itself). The runner exits when every listed job is finished; since jobs are
# appended as tuning studies are finalized, it is restarted while new jobs appear, until code adds FINAL_ALL_ADDED.
# End: FINAL_END (all jobs ok) or FINAL_STOP_<reason>. Bounded: 96 h.
REV=$CMONET_ROOT/not_released/revision; B=$CMONET_ROOT/not_released/revision/stageB; Q=$CMONET_ROOT/logs/regression/queue_logs_final; PY=${CMONET_PY_YSH_CHARGE:-python}
mkdir -p $CMONET_ROOT/logs/regression/queue_logs_final; T0=$(date +%s)
while [ $(( $(date +%s) - T0 )) -lt 345600 ]; do
  [ -f $CMONET_ROOT/logs/regression/queue_logs_final/STOP ] && { echo "$(date '+%F %T') STOP: $(cat $CMONET_ROOT/logs/regression/queue_logs_final/STOP)" > $CMONET_ROOT/not_released/revision/stageB/FINAL_STOP_disk_or_user; exit 1; }
  nd=$(cut -f1 $CMONET_ROOT/configs/regression/jobs_B_final.tsv | sort -u | wc -l); ok=$(grep -cP '\tOK' $CMONET_ROOT/logs/regression/queue_logs_final/manifest.tsv 2>/dev/null || echo 0)
  $PY $CMONET_ROOT/scripts/train_tune/gpu_queue3d.py $CMONET_ROOT/configs/regression/jobs_B_final.tsv $CMONET_ROOT/logs/regression/queue_logs_final --min_free_gb 10 --gpus_file $CMONET_ROOT/not_released/revision/stageB/gpus_final.txt >> $CMONET_ROOT/not_released/revision/stageB/queue_logs_final.out 2>&1
  e=$(grep -P '\tRUNNER_END\t' $CMONET_ROOT/logs/regression/queue_logs_final/manifest.tsv | tail -1); echo "$(date '+%F %T') runner ended: $e" >> $CMONET_ROOT/not_released/revision/stageB/driver_final.log
  echo "$e" | grep -q 'ok$' || { echo "$e" > $CMONET_ROOT/not_released/revision/stageB/FINAL_STOP_runner; exit 1; }
  if [ -f $CMONET_ROOT/not_released/revision/stageB/FINAL_ALL_ADDED ]; then date '+%F %T' > $CMONET_ROOT/not_released/revision/stageB/FINAL_END; exit 0; fi
  sleep 120
done
echo timeout > $CMONET_ROOT/not_released/revision/stageB/FINAL_STOP_timeout
