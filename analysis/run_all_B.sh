#!/bin/bash
CMONET_ROOT=${CMONET_ROOT:-$(d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); while [ "$d" != / ] && [ ! -e "$d/.cmonet_root" ]; do d=$(dirname "$d"); done; echo "$d")}  # [release: path root]
# Stage B (instruction 20, R59-2 .. R60): every analysis of the stage B log10 K_H regression runs, in the order of
# results_revision_v3/run_all_v3.sh (instruction 11) plus the stage B items. CPU only (CUDA_VISIBLE_DEVICES="").
# stdout+stderr of each step -> <out>/<item>/<step>_stdout.txt; step list and status -> <out>/run_all_B.log
# Instruction 25: gate FINAL2_END (completed tuning + retraining); + Descriptor RF, ungrouped / time benchmarks, tuning fill
# summary, comparison with the 07:04 analysis (analysis_incomplete_tuning_20261127, read only).
# Instruction 28: copy for the GCCA main model (common_B.py: GCCA first, GCCA fusion ablations; analysis/ = Mean-main, kept).
#   Gate gcca_main/GCCA_TRAIN_END; output stageB/analysis_gcca/; R60 not re-applied (verdict copied, GCCA reference only).
# Usage: run_all_B.sh            final run; needs stageB/FINAL2_END, writes into stageB/analysis/<item>/
#        run_all_B.sh --partial  test on the runs finished so far, writes into stageB/analysis/_partial/<item>/
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); SB=$CMONET_ROOT/not_released/revision/stageB; REV=$CMONET_ROOT/not_released/revision
PY="${CMONET_PY_YSH_CHARGE:-python} -B"   # -B: -I ignores PYTHONDONTWRITEBYTECODE
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
if [ "${1:-}" = "--partial" ]; then
  OUT=$H/_partial; export STAGEB_PARTIAL=1
  mkdir -p "$OUT"
  find "$OUT" -mindepth 1 -maxdepth 1 ! -name prefilter_gas -exec rm -rf {} +       # fresh test output (keeps R50 val predictions)
  find "$OUT/prefilter_gas" -mindepth 1 -maxdepth 1 ! -name val_predictions -exec rm -rf {} + 2>/dev/null
elif [ -z "${1:-}" ]; then
  :  # [release] the check for the training-queue end marker is removed (all runs are in results/runs)
  OUT=$H; export STAGEB_PARTIAL=0
else
  echo "usage: $0 [--partial]"; exit 2
fi
export STAGEB_OUT=$OUT
FREE=$(df -BG --output=avail "$H" | tail -1 | tr -dc 0-9)
[ "$FREE" -gt 10 ] || { echo "free disk ${FREE} GB <= 10 GB: not started"; exit 1; }
LOG=$OUT/run_all_B.log; : > "$LOG"; FAILED=()
step() {   # step <item dir> <log name> <script> [args...]
  local item=$1 name=$2; shift 2
  mkdir -p "$OUT/$item"
  echo "$(date '+%F %T') $item/$name" | tee -a "$LOG"
  if (cd "$H/$item" && $PY -I "$@") > "$OUT/$item/${name}_stdout.txt" 2>&1; then :; else
    echo "   FAILED (see $item/${name}_stdout.txt)" | tee -a "$LOG"; FAILED+=("$item/$name"); fi
}
echo "mode: ${1:-final}  out: $OUT  free disk: ${FREE} GB" | tee -a "$LOG"
step hyperparameter_tuning        hyperparameter_tuning        tuning_fill_B.py
step summary_tables        summary_tables        main_tables_B.py
step predictions    make_predictions   make_predictions_B.py
A=main_comparison; AO=$OUT/$A/analysis; mkdir -p "$AO"
step $A                 stats_cv5          stats_cv5_B.py
step $A                 paper_extras       paper_extras_B.py
step $A                 section_numbers    section_numbers_B.py
cp "$OUT/$A/section_numbers_stdout.txt" "$AO/section_numbers.json" 2>/dev/null
step $A                 aggregate_cv       aggregate_cv_B.py --out "$AO/aggregate_cv"
step $A                 aggregate_ungrouped_structure aggregate_ungrouped_B.py --tag random_nogroup_new --out "$AO/aggregate_cv/ungrouped_structure"
step $A                 aggregate_ungrouped_material  aggregate_ungrouped_B.py --tag random_nogroup_new_material --out "$AO/aggregate_cv/ungrouped_material" \
                        --group_file "$CMONET_ROOT/data/groups/groups_2676/split_assignment_new.csv"
step $A                 make_tables        make_tables_B.py
step $A                 r36_significance   r36_significance_B.py
step moformer_subset  r07_subset       r07_subset_B.py
step leakage  lookup_pairs     lookup_pairs_B.py
step leakage  r15_leakage      r15_leakage_B.py
step mixed_label_groups   r21_mixed_excluded r21_mixed_excluded_B.py
step evaluation_units       r35_eval_units   r35_eval_units_B.py
step operating_point  r40_operating    r40_operating_B.py
step shared_metal_linker        r43_polymorph    r43_polymorph_B.py
step duplicate_label_effects        r47_mechanism    r47_mechanism_B.py
step prefilter_gas     repredict        repredict_val_B.py $(ls -d "$CMONET_ROOT/results/runs/regression/group/best_gcca_f"?_s?? 2>/dev/null)
step prefilter_gas     r50              r50_analyze_B.py
step oms_lnysc            r33_lnysc        r33_lnysc_B.py
step model_size        model_size    fusion_params_B.py
step pooling_selection   instr27          instr27_main_model.py
step clipping           step7            step7_clip.py
echo "$(date '+%F %T') done; failed steps: ${#FAILED[@]} ${FAILED[*]:-}" | tee -a "$LOG"
[ ${#FAILED[@]} -eq 0 ]
