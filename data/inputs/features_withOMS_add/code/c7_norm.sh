#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# withOMS step 7: grid normalisation statistics (train structures of each fold only) with code/compute_norm_stats_B.py.
# Check: the same script on R33_oms/grids_fixed05 + R33 split files -> withOMS_check/norm_repro (vs R33_oms/norm_stats).
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
S=$CMONET_ROOT/not_released/revision/stageB_input; R=$CMONET_ROOT/not_released/revision/R33_oms; PY=${CMONET_PY_YSH_CHARGE:-python}
$PY $CMONET_ROOT/scripts/inputs_and_splits/compute_norm_stats_B.py --grid_dir $CMONET_ROOT/not_released/revision/R33_oms/grids_fixed05 --workers 24 --out $CMONET_ROOT/not_released/revision/stageB_input/withOMS_check/norm_repro \
  --split_files $CMONET_ROOT/not_released/revision/R33_oms/splits/group/split_fold{0,1,2,3,4}.json --names withoms_fold0 withoms_fold1 withoms_fold2 withoms_fold3 withoms_fold4
$PY $CMONET_ROOT/scripts/inputs_and_splits/compute_norm_stats_B.py --grid_dir $CMONET_ROOT/data/inputs/features_withOMS_add/grids_all --workers 24 --out $CMONET_ROOT/data/norm_stats/norm_withOMS_cn \
  --split_files $CMONET_ROOT/data/splits/split_withOMS_cn/cv5_folds/split_fold{0,1,2,3,4}.json --names withoms_fold0 withoms_fold1 withoms_fold2 withoms_fold3 withoms_fold4
