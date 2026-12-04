#!/bin/bash
# CrystalNets SingleNodes topology for all CIFs, 12 processes (~1 min compute + compile). Run from the package root:
#   . code/1_grouping/crystalnets/env.sh && bash code/1_grouping/crystalnets/run_crystalnets.sh [out_dir]
# default out_dir data/grouping/rebuild/crystalnets_singlenodes (paper output: data/grouping/crystalnets_singlenodes)
set -eu
: "${JL:?source env.sh first}"
O=${1:-data/grouping/rebuild/crystalnets_singlenodes}; mkdir -p "$O"
ls data/cifs | sed 's/\.cif$//' | sort > "$O/ids_all"
split -n l/12 -d -a 2 "$O/ids_all" "$O/ids_"
for f in "$O"/ids_[0-9][0-9]; do i=${f##*_}
  "$JL" code/1_grouping/crystalnets/run_cn_singlenodes.jl "$f" "$O/out_$i.tsv" data/cifs > "$O/log_$i.txt" 2>&1 &
done; wait
echo "done: $(cat "$O"/out_*.tsv | grep -vc '^coreid') structures"
