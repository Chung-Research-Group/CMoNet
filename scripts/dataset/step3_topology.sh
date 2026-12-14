#!/bin/bash
# Step 3. CrystalNets topology (SingleNodes) of the structures listed in an id file, in parallel processes.
#   bash scripts/dataset/step3_topology.sh <ids.txt> <cif_dir> <out_dir> [n_processes=8]
# Needs Julia 1.11 with CrystalNets 1.2.0 (the paper versions; environment/crystalnets_julia_versions.txt):
#   julia -e 'using Pkg; Pkg.add(name="CrystalNets", version="1.2.0")'
# Writes <out_dir>/out_NN.tsv (input of step 5) and log_NN.txt. Set JULIA to the julia executable if it is not on PATH.
set -euo pipefail
IDS=$1; CIF=$2; OUT=$3; NP=${4:-8}
JL=${JULIA:-julia}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$OUT"
split -n l/"$NP" -d -a 2 "$IDS" "$OUT/ids_"
for f in "$OUT"/ids_[0-9][0-9]; do
  i=${f##*_}
  "$JL" "$HERE/step3_topology.jl" "$f" "$OUT/out_$i.tsv" "$CIF" > "$OUT/log_$i.txt" 2>&1 &
done
wait
echo "topology: $(cat "$OUT"/out_*.tsv | grep -vc '^coreid') structures in $OUT"
