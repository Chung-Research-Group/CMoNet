#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# withOMS step 5a: CrystalNets 1.2.0 SingleNodes + reduced formula for the 163 OMS added structures (bundle cifs_added),
# same runner / Julia env / formula script as code/b6_cn_65.sh; plus 5 of the 65 re-run from the withOMS bundle CIFs
# (check vs grouping_cn/cn_65 and formula_features_65.csv). Output: grouping_cn/groups_withOMS/
set -u
export CUDA_VISIBLE_DEVICES=""
ROOT=$CMONET_ROOT; PKG=$CMONET_ROOT/not_released/MEFNet_package; S=$CMONET_ROOT/not_released/revision/stageB_input; O=$CMONET_ROOT/data/groups/groups_withOMS
PY=${CMONET_PY_YSH_CHARGE:-python}; CIF=$CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added
. $CMONET_ROOT/not_released/crystalnets/env.sh
cd $CMONET_ROOT/not_released/MEFNet_package
split -n l/12 -d -a 2 $CMONET_ROOT/data/groups/groups_withOMS/ids_163.txt $CMONET_ROOT/data/groups/groups_withOMS/cn_163/ids_
for f in $CMONET_ROOT/data/groups/groups_withOMS/cn_163/ids_[0-9][0-9]; do i=${f##*_}
  "$JL" code/1_grouping/crystalnets/run_cn_singlenodes.jl "$f" "$CMONET_ROOT/data/groups/groups_withOMS/cn_163/out_$i.tsv" $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added > "$CMONET_ROOT/data/groups/groups_withOMS/cn_163/log_$i.txt" 2>&1 &
done
"$JL" code/1_grouping/crystalnets/run_cn_singlenodes.jl $CMONET_ROOT/data/groups/groups_withOMS/check5_ids.txt $CMONET_ROOT/data/groups/groups_withOMS/cn_check5/out_00.tsv $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added > $CMONET_ROOT/data/groups/groups_withOMS/cn_check5/log_00.txt 2>&1 &
NPROC=8 $PY -I $CMONET_ROOT/scripts/group_key/formula_oms.py $CMONET_ROOT/data/groups/groups_withOMS/ids_163.txt $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added $CMONET_ROOT/data/groups/groups_withOMS/formula_features_163.csv > $CMONET_ROOT/data/groups/groups_withOMS/formula_163.log 2>&1
NPROC=5 $PY -I $CMONET_ROOT/scripts/group_key/formula_oms.py $CMONET_ROOT/data/groups/groups_withOMS/check5_ids.txt $CMONET_ROOT/not_released/revision/stageB_input/withOMS_bundle/mefnet_v3_withOMS_add_20261126/cifs_added $CMONET_ROOT/data/groups/groups_withOMS/formula_features_check5.csv > $CMONET_ROOT/data/groups/groups_withOMS/formula_check5.log 2>&1
wait
echo "$(date '+%F %T') CN 163 rows: $(cat $CMONET_ROOT/data/groups/groups_withOMS/cn_163/out_*.tsv | grep -vc '^coreid'); check5 rows: $(grep -vc '^coreid' $CMONET_ROOT/data/groups/groups_withOMS/cn_check5/out_00.tsv)"
date '+%F %T' > $CMONET_ROOT/data/groups/groups_withOMS/CN_END
