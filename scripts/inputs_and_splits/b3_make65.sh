#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 17, step 3: inputs of the 65 added structures -> revision/stageB_input/features_65/ only.
# Same scripts / settings as checked in step 2 (checks/b2_repro3.csv: max diff 0 on 3 existing structures).
# CIFs: bundle cifs_added65 (<coreid>.cif, PACMAN DDEC6). Labels: bundle id_prop_noOMS_binary (v3). MOFid: bundle mofid_v3_noOMS.csv.
# Stops (exit 1) if free disk < 10 GB before or after. Every step logs to features_65/logs/.
set -u
S=$CMONET_ROOT/not_released/revision/stageB_input; B=$CMONET_ROOT/data/dataset_v3; F=$CMONET_ROOT/not_released/revision/stageB_input/features_65; L=$CMONET_ROOT/not_released/revision/stageB_input/features_65/logs
ROOT=$CMONET_ROOT; PKG=$CMONET_ROOT/not_released/MEFNet_package; PY=$CMONET_ROOT/not_released/envs/ysh_charge/bin/python; PYP=$CMONET_ROOT/not_released/envs/ysh_pmt3/bin/python
CIF=$CMONET_ROOT/data/dataset_v3/cifs_added65; W=${1:-16}
mkdir -p $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs
disk() { f=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); echo "$(date '+%F %T') $1 free ${f} GB" | tee -a $CMONET_ROOT/not_released/revision/stageB_input/features_65/disk_log.txt; [ $f -lt 10 ] && { echo "STOP: < 10 GB" | tee -a $CMONET_ROOT/not_released/revision/stageB_input/features_65/disk_log.txt; exit 1; }; }
disk start
# labels (v3 bundle) in the mof_id,label layout of the package label file; pseudo split = all 65 in train
$CMONET_ROOT/not_released/envs/ysh_charge/bin/python -I - <<PYEOF
import json, pandas as pd
a = pd.read_csv('$CMONET_ROOT/data/dataset_v3/lists/added_65_vs_paper.csv'); ids = sorted(a.coreid)
lab = pd.read_csv('$CMONET_ROOT/data/dataset_v3/dataset/id_prop_noOMS_binary.csv').set_index('coreid').KH_Label
pd.DataFrame(dict(mof_id=ids, label=[int(lab[i]) for i in ids])).to_csv('$CMONET_ROOT/not_released/revision/stageB_input/features_65/labels_65.csv', index=False)
json.dump(dict(train=ids, val=[], test=[]), open('$CMONET_ROOT/not_released/revision/stageB_input/features_65/split65_all_train.json', 'w'))
open('$CMONET_ROOT/not_released/revision/stageB_input/features_65/ids_65.txt', 'w').write('\n'.join(ids) + '\n'); print(len(ids), 'ids')
PYEOF
echo "$(date '+%F %T') graphs"; $CMONET_ROOT/not_released/envs/ysh_charge/bin/python $CMONET_ROOT/scripts/inputs_and_splits/make_graphs_B.py $CMONET_ROOT/data/dataset_v3/cifs_added65 $CMONET_ROOT/not_released/revision/stageB_input/features_65/graphs 65 $W > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/graphs.log 2>&1; tail -1 $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/graphs.log
echo "$(date '+%F %T') grids"; $CMONET_ROOT/not_released/envs/ysh_charge/bin/python $CMONET_ROOT/cmonet/features/generate_grids_fixed05.py --cif_dir $CMONET_ROOT/data/dataset_v3/cifs_added65 --out_dir $CMONET_ROOT/not_released/revision/stageB_input/features_65/grids_fixed05 --workers $W \
  --stats_csv $CMONET_ROOT/not_released/revision/stageB_input/features_65/grids_stats.csv --failed_csv $CMONET_ROOT/not_released/revision/stageB_input/features_65/grids_failed.csv > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/grids.log 2>&1; tail -1 $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/grids.log
echo "$(date '+%F %T') cgcnn"; $CMONET_ROOT/not_released/envs/ysh_charge/bin/python $CMONET_ROOT/benchmarks/models/cgcnn/prepare_cgcnn_data.py --cif_dir $CMONET_ROOT/data/dataset_v3/cifs_added65 --label_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/labels_65.csv --split_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/split65_all_train.json \
  --atom_init $CMONET_ROOT/not_released/cv5_work/MEFNet_classifier/3_Benchmark/1_CGCNN/data/cgcnn_root/atom_init.json --outdir $CMONET_ROOT/not_released/revision/stageB_input/features_65/cgcnn_root > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/cgcnn_prep.log 2>&1
$CMONET_ROOT/not_released/envs/ysh_charge/bin/python $CMONET_ROOT/benchmarks/models/cgcnn/cache_graphs.py --data_root $CMONET_ROOT/not_released/revision/stageB_input/features_65/cgcnn_root --workers $W > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/cgcnn_cache.log 2>&1; tail -3 $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/cgcnn_cache.log | head -1
echo "$(date '+%F %T') pmt"; $CMONET_ROOT/not_released/envs/ysh_pmt3/bin/python $CMONET_ROOT/benchmarks/models/pmt/prepare_pmt_cifs.py --stage pre --cif_dir $CMONET_ROOT/data/dataset_v3/cifs_added65 --label_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/labels_65.csv --split_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/split65_all_train.json \
  --root_cifs $CMONET_ROOT/not_released/revision/stageB_input/features_65/pmt_cifs --root_dataset $CMONET_ROOT/not_released/revision/stageB_input/features_65/pmt_prepared > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/pmt_pre.log 2>&1
(cd $CMONET_ROOT/not_released/revision/stageB_input/features_65 && $CMONET_ROOT/not_released/envs/ysh_pmt3/bin/python -c "
from moftransformer.utils import prepare_data
prepare_data('$CMONET_ROOT/not_released/revision/stageB_input/features_65/pmt_cifs', '$CMONET_ROOT/not_released/revision/stageB_input/features_65/pmt_prepared', downstream='hydrophobicity')
" > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/pmt_prepare.log 2>&1); echo "pmt rc $?"
echo "$(date '+%F %T') moformer"; $CMONET_ROOT/not_released/envs/ysh_charge/bin/python $CMONET_ROOT/benchmarks/models/moformer/prepare_moformer_data.py --source $CMONET_ROOT/data/dataset_v3/mofid/mofid_v3_noOMS.csv --label_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/labels_65.csv \
  --split_file $CMONET_ROOT/not_released/revision/stageB_input/features_65/split65_all_train.json --outdir $CMONET_ROOT/not_released/revision/stageB_input/features_65/moformer > $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/moformer.log 2>&1; grep -E "converted|failed" $CMONET_ROOT/not_released/revision/stageB_input/features_65/logs/moformer.log | head -3
disk end
echo "$(date '+%F %T') done" > $CMONET_ROOT/not_released/revision/stageB_input/features_65/MAKE65_END
