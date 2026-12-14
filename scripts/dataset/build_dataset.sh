#!/bin/bash
# Build the CMoNet data set from CoRE MOF 2024: CIFs, structure checks, labels, duplicate groups, splits, model inputs.
#   bash scripts/dataset/build_dataset.sh <core_dir> <work_dir>
# <core_dir> must hold (see scripts/dataset/README.md):
#   ASR_data.csv           CoRE MOF 2024 ASR table (coreid, refcode, Metal Types, Has OMS, mofid-v1/v2, KH_Classes, ...)
#   ASR_water.csv          water Henry's constants (coreid, K_H(mmol/g) Pa))
#   checkers/              MOSAEC/, MOFChecker/, Chen-Manz/ each with CoREMOF_v8.csv
#   CoREMOF2024DB/         the unpacked database (CIF files with PACMAN charges)
# Environment: PY = python of the CMoNet environment (default python), MC_PY = python of an environment with
# MOFClassifier 0.1.2 (default: $PY), JULIA = julia with CrystalNets 1.2.0 (default julia), NP = processes (default 8).
# Steps already done (output present) are skipped; delete an output to redo its step.
set -euo pipefail
CORE=$(cd "$1" && pwd); W=$2; mkdir -p "$W"; W=$(cd "$W" && pwd)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-python}; MC_PY=${MC_PY:-$PY}; NP=${NP:-8}
step() { echo; echo "== $(date '+%F %T') $*"; }

step 0 CIF files
[ -d "$W/cifs" ] || $PY "$HERE/step0_collect_cifs.py" --asr "$CORE/ASR_data.csv" --core_dir "$CORE/CoREMOF2024DB" --out "$W/cifs"
step 1 MOFClassifier scores
[ -f "$W/mofclassifier_scores.done" ] || { $MC_PY "$HERE/step1_mofclassifier.py" --cif_dir "$W/cifs" --out "$W/mofclassifier_scores.csv" && touch "$W/mofclassifier_scores.done"; }
step 2 filtering, labels, K_H
[ -f "$W/filtered/labels.csv" ] || $PY "$HERE/step2_filter.py" --asr "$CORE/ASR_data.csv" --water "$CORE/ASR_water.csv" \
    --checkers "$CORE/checkers" --mofclassifier "$W/mofclassifier_scores.csv" --outdir "$W/filtered"
tail -n +2 "$W/filtered/labels.csv" | cut -d, -f1 > "$W/ids.txt"
step 3 CrystalNets topology
ls "$W"/topology/out_*.tsv >/dev/null 2>&1 || bash "$HERE/step3_topology.sh" "$W/ids.txt" "$W/cifs" "$W/topology" "$NP"
step 4 reduced formula
[ -f "$W/formula.csv" ] || $PY "$HERE/step4_formula.py" --cif_dir "$W/cifs" --ids "$W/filtered/labels.csv" --out "$W/formula.csv" --workers "$NP"
step 5 duplicate groups
[ -f "$W/groups.csv" ] || $PY "$HERE/step5_groups.py" --table "$W/filtered/ASR_data_without_error_unlabeled_OMS.csv" \
    --topology "$W/topology/out_*.tsv" --formula "$W/formula.csv" --out "$W/groups.csv"
step 6 grouped 5-fold splits
[ -f "$W/splits/split_fold4.json" ] || $PY "$HERE/step6_splits.py" --groups "$W/groups.csv" --outdir "$W/splits"
step 7 model inputs
mkdir -p "$W/cifs_used"; while read -r i; do ln -sf "$W/cifs/$i.cif" "$W/cifs_used/$i.cif"; done < "$W/ids.txt"
[ -d "$W/graphs" ] || $PY "$ROOT/scripts/generate_graphs.py" --cif_dir "$W/cifs_used" --output_dir "$W/graphs"
[ -d "$W/grids" ] || $PY "$ROOT/scripts/generate_grids.py" --cif_dir "$W/cifs_used" --output_dir "$W/grids" --workers "$NP"
echo
echo "done. Train with:  $PY $ROOT/scripts/train.py --label_file $W/filtered/target.csv --target_col 'K_H(mmol/g) Pa)' --log10 \\"
echo "    --split_file $W/splits/split_fold0.json --group_file $W/groups.csv --graph_dir $W/graphs --grid_dir $W/grids --run_name my_run"
