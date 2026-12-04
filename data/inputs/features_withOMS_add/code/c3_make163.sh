#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# withOMS step 3: graphs and fixed 0.5 A energy grids of the 163 OMS added structures, same scripts / settings as
# code/b3_make65.sh (make_graphs_B.py; revision/code/features/generate_grids_fixed05.py defaults: spacing 0.5, probe 1.4).
# CIFs: withOMS bundle cifs_added (PACMAN). Stops if free disk < 15 GB. CPU only.
set -u
export CUDA_VISIBLE_DEVICES=""
S=$CMONET_ROOT/not_released/revision/stageB_input; F=$CMONET_ROOT/data/inputs/features_withOMS_add; L=$CMONET_ROOT/data/inputs/features_withOMS_add/logs; ROOT=$CMONET_ROOT
PY=${CMONET_PY_YSH_CHARGE:-python}; CIF=$CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added; W=${1:-24}
IDS=$(cat $CMONET_ROOT/data/groups/groups_withOMS/ids_163.txt)
mkdir -p $CMONET_ROOT/data/inputs/features_withOMS_add/logs
disk() { f=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "$(date '+%F %T') $1 free ${f} GB" | tee -a $CMONET_ROOT/data/inputs/features_withOMS_add/disk_log.txt; [ $f -lt 15 ] && { echo "STOP: < 15 GB" | tee -a $CMONET_ROOT/data/inputs/features_withOMS_add/disk_log.txt; exit 1; }; }
disk start
echo "$(date '+%F %T') graphs"; $PY $CMONET_ROOT/scripts/inputs_and_splits/make_graphs_B.py $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added $CMONET_ROOT/data/inputs/features_withOMS_add/graphs 163 $W --only $IDS > $CMONET_ROOT/data/inputs/features_withOMS_add/logs/graphs.log 2>&1; tail -1 $CMONET_ROOT/data/inputs/features_withOMS_add/logs/graphs.log
disk graphs
echo "$(date '+%F %T') grids"; $PY $CMONET_ROOT/cmonet/features/generate_grids_fixed05.py --cif_dir $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added --out_dir $CMONET_ROOT/data/inputs/features_withOMS_add/grids_fixed05 --workers $W \
  --stats_csv $CMONET_ROOT/data/inputs/features_withOMS_add/grids_stats.csv --failed_csv $CMONET_ROOT/data/inputs/features_withOMS_add/grids_failed.csv --only $IDS > $CMONET_ROOT/data/inputs/features_withOMS_add/logs/grids.log 2>&1; tail -1 $CMONET_ROOT/data/inputs/features_withOMS_add/logs/grids.log
disk end
echo "$(date '+%F %T') done" > $CMONET_ROOT/data/inputs/features_withOMS_add/MAKE163_END
