#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 18, step 1: CrystalNets 1.2.0 SingleNodes + reduced formula for the 65 added structures, and the same for 5
# existing structures (check against the paper outputs). Same Julia env and runner as the paper / R33:
#   crystalnets/env.sh ; $JL MEFNet_package/code/1_grouping/crystalnets/run_cn_singlenodes.jl ids out.tsv cif_dir  (unchanged)
#   formula: revision/code/r33/formula_oms.py ids cif_dir out.csv (R33 copy of formula_features.py, ids / CIF dir as args)
set -u
ROOT=$CMONET_ROOT; PKG=$CMONET_ROOT/not_released/MEFNet_package; S=$CMONET_ROOT/not_released/revision/stageB_input; O=$CMONET_ROOT/data/groups
PY=${CMONET_PY_YSH_CHARGE:-python}; CIF65=$CMONET_ROOT/data/dataset_v3/cifs_added65
. $CMONET_ROOT/not_released/crystalnets/env.sh
mkdir -p $CMONET_ROOT/data/groups/cn_65 $CMONET_ROOT/data/groups/cn_check5
cd $CMONET_ROOT/not_released/MEFNet_package
split -n l/8 -d -a 2 $CMONET_ROOT/data/groups/ids_65.txt $CMONET_ROOT/data/groups/cn_65/ids_
for f in $CMONET_ROOT/data/groups/cn_65/ids_[0-9][0-9]; do i=${f##*_}
  "$JL" code/1_grouping/crystalnets/run_cn_singlenodes.jl "$f" "$CMONET_ROOT/data/groups/cn_65/out_$i.tsv" $CMONET_ROOT/data/dataset_v3/cifs_added65 > "$CMONET_ROOT/data/groups/cn_65/log_$i.txt" 2>&1 &
done
"$JL" code/1_grouping/crystalnets/run_cn_singlenodes.jl $CMONET_ROOT/data/groups/check5_ids.txt $CMONET_ROOT/data/groups/cn_check5/out_00.tsv $CMONET_ROOT/not_released/MEFNet_package/data/cifs > $CMONET_ROOT/data/groups/cn_check5/log_00.txt 2>&1 &
NPROC=16 $PY -I $CMONET_ROOT/scripts/group_key/formula_oms.py $CMONET_ROOT/data/groups/ids_65.txt $CMONET_ROOT/data/dataset_v3/cifs_added65 $CMONET_ROOT/data/groups/formula_features_65.csv > $CMONET_ROOT/data/groups/formula_65.log 2>&1
NPROC=5 $PY -I $CMONET_ROOT/scripts/group_key/formula_oms.py $CMONET_ROOT/data/groups/check5_ids.txt $CMONET_ROOT/not_released/MEFNet_package/data/cifs $CMONET_ROOT/data/groups/formula_features_check5.csv > $CMONET_ROOT/data/groups/formula_check5.log 2>&1
wait
echo "$(date '+%F %T') CN 65 rows: $(cat $CMONET_ROOT/data/groups/cn_65/out_*.tsv | grep -vc '^coreid'); check5 rows: $(grep -vc '^coreid' $CMONET_ROOT/data/groups/cn_check5/out_00.tsv)"
date '+%F %T' > $CMONET_ROOT/data/groups/CN_END
