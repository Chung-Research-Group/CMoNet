#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Instruction 17, step 4: grid normalisation statistics for the v3 split and split_v2keep (cv5 folds 0-4 and 8:1:1).
# grids_v3_all/ = symlinks: 2,609 common -> revision/inputs_v2/grids_fixed05, 65 added -> features_65/grids_fixed05.
# compute_norm_stats_B.py = copy of revision/code/compute_norm_stats.py (split files as arguments; reproduced
# inputs_v2/norm_stats/group_fold0.json exactly, checks/norm_repro). Existing statistics are not touched.
set -eu
S=$CMONET_ROOT/not_released/revision/stageB_input; B=$CMONET_ROOT/data/dataset_v3; PY=${CMONET_PY_YSH_CHARGE:-python}
mkdir -p $CMONET_ROOT/data/inputs/grids_v3_all $CMONET_ROOT/not_released/revision/stageB_input/norm_v3/_split_files $CMONET_ROOT/not_released/revision/stageB_input/norm_v2keep
$PY -I - <<PYEOF
import json, os, pandas as pd
from pathlib import Path
S = Path('$CMONET_ROOT/not_released/revision/stageB_input'); V2 = Path('$CMONET_ROOT/not_released/revision/inputs_v2/grids_fixed05')
L = pd.read_csv(S / 'lists/v3_noOMS_2674.csv')
for i, new in zip(L.coreid, L.added):
    src = (S / 'features_65/grids_fixed05' if new else V2) / f'{i}.npz'; dst = S / 'grids_v3_all' / f'{i}.npz'
    assert src.exists(), src
    if not dst.is_symlink():
        os.symlink(src, dst)
a = pd.read_csv('$CMONET_ROOT/data/dataset_v3/splits/noOMS/split_8_1_1/split_assignment.csv')
json.dump({s: sorted(a.coreid[a.split == s]) for s in ('train', 'val', 'test')}, open(S / 'norm_v3/_split_files/split_8_1_1.json', 'w'))
print(len(list((S / 'grids_v3_all').glob('*.npz'))), 'grids linked')
PYEOF
$PY $CMONET_ROOT/scripts/inputs_and_splits/compute_norm_stats_B.py --grid_dir $CMONET_ROOT/data/inputs/grids_v3_all --workers 16 --out $CMONET_ROOT/not_released/revision/stageB_input/norm_v3 \
  --split_files $CMONET_ROOT/data/dataset_v3/splits/noOMS/cv5_folds/split_fold{0,1,2,3,4}.json $CMONET_ROOT/not_released/revision/stageB_input/norm_v3/_split_files/split_8_1_1.json \
  --names cv5_fold0 cv5_fold1 cv5_fold2 cv5_fold3 cv5_fold4 split_8_1_1
$PY $CMONET_ROOT/scripts/inputs_and_splits/compute_norm_stats_B.py --grid_dir $CMONET_ROOT/data/inputs/grids_v3_all --workers 16 --out $CMONET_ROOT/not_released/revision/stageB_input/norm_v2keep \
  --split_files $CMONET_ROOT/not_released/revision/stageB_input/split_v2keep/cv5_folds/split_fold{0,1,2,3,4}.json $CMONET_ROOT/not_released/revision/stageB_input/split_v2keep/split_8_1_1/split.json \
  --names cv5_fold0 cv5_fold1 cv5_fold2 cv5_fold3 cv5_fold4 split_8_1_1
