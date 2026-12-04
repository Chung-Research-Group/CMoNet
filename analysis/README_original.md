# Stage B analysis (instruction 20: R59-2 to R60; rebuilt for instruction 25)

Analysis of the stage B runs. These are the paper models, retrained as **log10 K_H regression** on the v3 noOMS dataset (2,674 = 2,609 paper + 65 added).

- Nothing here trains a model.
- The only model evaluation is the CPU re-prediction of the R50 validation sets.
- Every script is a documented copy or adaptation of the instruction-11 (v3) script it replaces. The first lines of each script list its changes.

## How to run

| command | when | output |
|---|---|---|
| `./run_all_B.sh` | after `stageB/FINAL2_END` exists (it refuses otherwise; instruction 25) | `analysis/<item>/` next to the scripts |
| `./run_all_B.sh --partial` | test on the runs finished so far | `analysis/_partial/<item>/`, cleared at each start except the cached R50 val predictions |

- The stdout and stderr of each step go to `<out>/<item>/<step>_stdout.txt`.
- The step list and status go to `<out>/run_all_B.log`.
- The script exits non-zero if any step failed. A failed step does not stop the remaining steps.
- Everything runs on the CPU:
  - `CUDA_VISIBLE_DEVICES=""`
  - 4 BLAS and torch threads
  - `python -I` and `PYTHONDONTWRITEBYTECODE=1`
- The script does not start if free disk is ≤ 16 GB. Its own outputs take a few MB.

Step order follows `results_revision_v3/run_all_v3.sh`, plus the stage B items:

1. inventory
2. main tables
3. R13
4. R36 statistics: stats_cv5, paper_extras, section_numbers, aggregate_cv, aggregate_ungrouped ×2, make_tables, r36_significance
5. R07
6. R15 (look-up pairs first)
7. R21
8. R35
9. R40
10. R43
11. R47
12. R50: re-prediction, then analysis
13. R59-4
14. R59-5
15. R60
16. Step 7

## Conventions (all scripts, `common_B.py`)

- **Data:**
  - Labels: `stageB/data/labels_v3.csv`.
  - Target: `stageB/data/target_v3.csv`, log10 of `K_H(mmol/g) Pa)`.
  - The true label equals log10 K_H > −3 for all 2,674 structures (asserted).
- **Groups:** `stageB_input/grouping_cn/groups_2676/split_assignment_new.csv`, restricted to the 2,674 v3 structures.
  - The 2 structures removed in v3 are in that file only so that the paper groups form as before.
  - They are dropped here, so group sizes, and with them the leakage flags of R15, R47 and R53, count dataset structures only.
- **Splits** (as `stageB/code/make_jobs_B_final.py`):
  - group cv5: `split_v2keep_cn/cv5_folds`
  - ungrouped: `split_other/ungrouped`
  - time: `split_other/time`
  - with OMS: `split_withOMS_cn/cv5_folds_reg`, groups `groups_withOMS`
- **Score:** predicted log10 K_H (`log10_KH_pred`) replaces the probability `y_pred_proba`.
  - Hydrophilic if score ≥ −3. The rule is "≥", as `train_reg_A.py` / `regA_common.py`; no prediction equals −3 exactly in practice.
  - ROC-AUC, PR-AUC and the bootstraps use the score as it is.
- **Unit:** material = (group_id, label).
  - Its score is the mean of its structures' predictions.
  - Its true log10 K_H is the mean of its structures' values. This is used for MAE, RMSE, R² and Spearman, as in stage A `analyze_A.py`.
- **Aggregation** (v3 / stage A convention):
  - Each metric is computed per run.
  - The split value is the mean over the 3 seeds.
  - The table value is the mean (SD, ddof 1) over the 5 splits.
  - NB test: Nadeau–Bengio corrected paired t on the split values, 1/J + 0.2/0.7, df J − 1. J = 5 when complete.
  - Bootstraps are as in the v3 script of each item:
    - stats_cv5: fold-cluster, 2,000 draws
    - R59-5 and R60: stage A `cluster_boot`, 10,000 draws
- **Finished run:** `results.json` and `test_predictions.csv` both exist.
  - Missing runs are skipped with a `[skip] ...` line in the stdout file and never cause a crash.
  - A split enters a split-wise statistic only when all 3 seeds of that split exist. Tables mark incomplete models `[j/5 splits]`.

## Folders, and the adaptations of each v3 script

| folder | script(s) | v3 source | adaptation |
|---|---|---|---|
| `inventory/` | `inventory_B.py` | new | Finished, queued and missing runs per experiment (design vs `jobs_B_final.tsv`) |
| `summary_tables/` | `main_tables_B.py` | `R36…/make_tables.py` + stage A `analyze_A.py` | **Item 1.** Table 1 and Table 2 (mean (SD), per-split values) with ROC-AUC, accuracy, F1, MCC, hydrophilic and hydrophobic recall, MAE, RMSE, R², Spearman. Further tables, described below the table: ungrouped, time, R48 + NB tests, R33. `--thr` and `--groups_only` serve R59-4 |
| `predictions/` | `make_predictions_B.py` | `R13…/make_predictions.py` | Stage B runs; column `score` instead of `y_pred_proba`; missing runs skipped (v3 asserted 15) |
| `main_comparison/` | `stats_cv5_B.py`, `paper_extras_B.py`, `section_numbers_B.py`, `aggregate_cv_B.py`, `aggregate_ungrouped_B.py`, `make_tables_B.py`, `r36_significance_B.py` | same names | Described below the table |
| `moformer_subset/` | `r07_subset_B.py` | `r07_subset.py` | Score / −3. The common set is formed from the models present |
| `leakage/` | `lookup_pairs_B.py`, `r15_leakage_B.py` | `revision/code/r53_lookup.py` (look-up part), `r15_leakage.py` | Look-up pairs recomputed on the stage B ungrouped split. Models: CMoNet (Mean) only. R26 without the v1-package columns |
| `mixed_label_groups/` | `r21_mixed_excluded_B.py` | `r21_mixed_excluded.py` | Mixed-label groups from groups_2676 on the 2,674 (still 33 groups / 228 structures). Descriptor RF rows dropped |
| `evaluation_units/` | `r35_eval_units_B.py` | `r35_eval_units.py` | Score / −3 for structure, material and group-majority units |
| `operating_point/` | `r40_operating_B.py` | `r40_operating.py` | Operating point −3. Hydrophobic PR-AUC uses −score. **Brier score dropped** (needs a probability) |
| `shared_metal_linker/` | `r43_polymorph_B.py` | `r43_polymorph.py` | MOFid-v1 from the v3 bundle `mofid_v3_noOMS.csv` (all 2,674; identical to fig1_data on the common 2,609); stage B cv5 splits |
| `duplicate_label_effects/` | `r47_mechanism_B.py` | `r47_mechanism.py` | Class at −3. "Mean probability of the true class" replaced by the **mean margin toward the true class**: score + 3 for hydrophilic units, −3 − score for hydrophobic ones; > 0 means the correct side. CMoNet (Mean) only |
| `prefilter_gas/` | `repredict_val_B.py`, `r50_analyze_B.py` | `repredict_val.py`, `r50_analyze.py` | Described below the table |
| `R59_4_thresholds/` | `r59_4_thresholds.py` | new; runs `main_tables_B.py --thr t` | **Item 3.** Described below the table |
| `R59_5_cls_vs_reg/` | `r59_5_cls_vs_reg.py` | stage A `analyze_A.py` | **Item 4.** Described below the table |
| `R60_grid_rule/` | `r60_grid_rule.py` | rule form of R54 (`v2_vs_v3/analysis_v3.py`) | **Item 5.** Described below the table |
| `clipping/` | `step7_clip.py` | new | **Item 6.** Described below the table |

Further notes on some rows:

- **`summary_tables/`, the further tables:**
  - The time table is per seed: mean (SD) over 3 seeds, plus the group-CV reference.
  - The R33 table covers all, non-OMS and OMS test structures, plus the Ln/Y/Sc evaluation-only exclusion (2-2a).
- **`main_comparison/`:**
  - Input is R13; score / −3.
  - Stage B MOFormer prefix: `moformer`.
  - Pairs with missing models are skipped.
  - Section 3.4 (random vs group) and Figure 3b: CMoNet (Mean) only.
  - `aggregate_cv`: test-set checks against the stage B MOFormer and PMT data, and the regression `results.json` keys. `hydrophilic_f1` is not checked because it is not stored.
  - `section_numbers`: v3 dataset table and stage B runs and splits.
  - `make_tables`: no Descriptor RF rows.
- **`prefilter_gas/`:**
  - `train_reg_A.py` saves **no val predictions**, so `best.pt` of every `best_none` run is re-predicted on the **CPU** (4 threads, about 15 s per run).
  - Output: the regression value instead of the softmax.
  - The analysis is the original code with the score in place of p: thresholds are chosen on the val scores, in log10 K_H units.
  - Sanity check (`check_test_repredict_vs_stored.csv`): CPU re-prediction vs the stored GPU test predictions. In the partial test, max |diff| was 9.6e-4 log10 units with 0 class flips.
- **`R59_4_thresholds/`:**
  - Predictions unchanged. Label and decision threshold both at t = −5.3, −4, −3 and −2.
  - Material = (group, label at t).
  - Outputs:
    - Tables 1 and 2 with all metrics per t (`thr_<t>/tables.md`)
    - side-by-side ROC-AUC and MCC
    - class balance
    - English caption draft with the ≥ 1,000 Pa / Moghadam et al. limitation (`R59_4_tables.md`)
- **`R59_5_cls_vs_reg/`:**
  - Per model (13): classification ROC-AUC mean (SD) and per split vs stage B regression, with difference, splits won, NB p and bootstrap CI.
  - Classification runs: `runs_v3/group` for the 10 CMoNet models, package CGCNN, package MOFormer (`moformer_orig`) and R05 PMT, as in `analyze_A.py` and the v3 tables.
- **`R60_grid_rule/`:**
  - Rule: Mean − w/o grid ≥ 0.01 and ≥ 4/5 splits → "grid is a contributor", else "no detectable effect".
  - The charge effect (Graph only − Graph only w/o charge) gets the same numbers, without a verdict.
  - `r60_verdict.md` is written only when all 30 runs exist.
- **`clipping/`:**
  - Graph only trained on the target clipped to [−6, 0] vs the normal Graph only.
  - ROC-AUC per split, mean, difference and splits won, plus an NB p for information.
  - MAE is computed against the unclipped target.

## Choices made where the instruction was open (closest to the instruction-11 scripts)

1. **Hard-label rule:** predicted ≥ −3 is hydrophilic. The true label is log10 K_H > −3. This is the stage A rule (`regA_common.py`).
   - In R59-4 the same rule is used at t.
   - At t ≠ −3 the material unit is (group, label at t), so materials are re-formed for each threshold.
2. **Scope of R59-4:** the classification metrics of Tables 1 and 2 (all models, all metrics) are recomputed at each threshold.
   - The R59-3 analyses (R15, R21, R35, …) are given at −3 only.
3. **Partial runs:**
   - A split counts only with all 3 seeds.
   - In the partial test the NB correction uses 1/J with J = the number of available splits. This is the formula of `revision/code/stats_nb.py`, and is identical for J = 5.
   - The complete final run is unaffected.
4. **Benchmarks under other splits:** stage B has no ungrouped, time or with-OMS runs of CGCNN, PMTransformer or MOFormer, and no Descriptor RF regression.
   - Affected: Figure 3b/4, R15, R26, R47, R53 and Section 3.4, which give CMoNet (Mean) only, and R49, which has no CGCNN, PMT or RF rows.
   - Rows that need those runs are omitted and noted.
5. **R59-5 bootstrap:** classification (paper 2,611 set) and regression (v3 2,674 set) differ in the 65 added structures, so the fold-cluster bootstrap uses the structures common to both test sets of each split.
   - Means, NB tests and splits won use each model's full test set, paired by split. Split k is the same paper CrystalNets fold for the 2,609 common structures.
   - `reg_auc_common` shows the regression ROC-AUC on the common set.
6. **R60 applied exactly once:**
   - The script never applies the rule in `--partial` mode, and does not apply it unless all 30 runs exist.
   - If `r60_verdict.md` already exists, the rule is not re-applied; the existing verdict is printed.
7. **R40 Brier** is not reported. **R47** reports a log10 margin instead of a probability.
8. **R33:**
   - The Ln/Y/Sc flag comes from the v3 dataset 'Metal Types' (`mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv`). It covers 5,132 structures, OMS included.
   - The OMS flag is 'Has OMS' from the same table.
   - The CIF cross-check of v3 is not repeated.

## Not done, and why

- **R33 2-2b** (Ln/Y/Sc removed from training): there are no stage B runs. Only 2-2a (removal at evaluation) is computed.
- **R49:**
  - The Descriptor RF and the CGCNN / PMT time-split runs are not part of stage B.
  - The between-model MOF bootstrap of the v3 R49 script is not ported. The time table gives mean (SD) over seeds and the group-CV difference.
- **R37** (regression vs classification of instruction 7): superseded by R59-5 and stage A, so not repeated.
- **v2_vs_v3 and the figure rebuild** of `run_all_v3.sh`: not requested for stage B, so not ported.
- **CGCNN fold 3:** `stageB/params_final/tuneB_C_cgcnn_f3.json` does not exist, so `jobs_B_final.tsv` has only 12 of 15 CGCNN jobs (as of 2026-11-27 03:20).
  - Unless it is added before FINAL_END, every CGCNN row is based on 4/5 splits and marked `[4/5 splits]`.
  - The common sets of `aggregate_cv` exclude fold 3, because that fold is never complete for all 13 models.

## Instruction 25 (2026-11-27): rebuilt after the completed tuning

This folder was rebuilt from the scripts, not the outputs, of `../analysis_incomplete_tuning_20261127/`. That folder holds the 07:04 analysis on the incomplete tuning; it is kept untouched as the record, and its R60 verdict stays there. This folder starts with no `r60_verdict.md`.

### What changed
- **Gate:** `run_all_B.sh` final mode needs `stageB/FINAL2_END`, i.e. the tuning fill (`params_final2/`) and the retraining of the changed models are done. `--partial` works as before, into `_partial/`.
- **Run names:**
  - Retrained runs are at the original names.
  - The old runs of changed models are at `<run>_incomplete_tuning_20261127`. No loader reads those; every loader takes exact run names.
- **New runs, same evaluation (`common_B.py`):**
  - **Descriptor RF, group cv5** (`runs/rf/rf_f{k}_s{s}`, `stageB/code/rf_reg_B.py`): added to the Table 1 row of the main tables, R36 `make_tables`, R21, R59-4 and R59-5. It is not added to R35 / R40, which had no RF row in v3.
    - In R59-5 the classification counterpart is the v3 Table 1 row "Descriptor RF (PI)" (`pi_v2/figure_data/descriptor_baseline_runs.csv`).
    - That row has no stored material predictions, so its bootstrap CI is n/a.
  - **Ungrouped benchmarks** (`runs/ungrouped_bench/{cgcnn,moformer,pmt}/<m>_f{k}_s{s}`): used in R13 `predictions_ungrouped.csv`, the R36 Section 3.4 comparison, Figure 3b (`leakage_material.json`), `aggregate_ungrouped`, R15 / R26 / R53, R47 and the main-table ungrouped rows, everywhere v3 had benchmark rows.
    - The leakage flag of MOFormer is computed exactly as in v3, from the structures in the MOFormer test predictions.
  - **Time benchmarks** (`runs/time_bench/{cgcnn,pmt,rf}/<m>_time_s{s}`): R49 rows CGCNN, PMTransformer and Descriptor RF in `summary_tables/Table_time.csv`.
    - The v3 between-model MOF bootstrap is ported (`time_bootstrap_pairs.csv`: seed-mean material scores, 2,000 draws, rng 0).
- **R33 Ln/Y/Sc:** the 2-2a subset analysis (Ln/Y/Sc removed from the test set only) is also run on the with-OMS runs (`runs/R33_withoms`).
  - It adds an NB test (removed − full test, same runs) and the Ln/Y/Sc share among structures with log10 K_H > 0 and > 2. The share is computed from the 'Metal Types' flag.
  - 2-2b remains not computable, because no Ln/Y/Sc-free training exists.
- **`hyperparameter_tuning/`** (`tuning_fill_B.py`) writes two tables:
  - Per study, from `studies/*/fill_summary.json` (`fill_B.py`): COMPLETE / FAIL / accumulation counts and best val AUC before and after the fill, R28 flags and result, and the final source.
  - "Changed models": whether `params_final2` best_params differ from `params_final_incomplete_tuning_20261127`, which is the rule of `make_jobs_B_final2.py`.
    - It also lists the dependent runs and whether each was retrained. A run counts as retrained when its old folder was renamed.
  - Studies without `fill_summary.json` are skipped with a note.
- **`compare_vs_incomplete/`** (`compare_B.py`) compares the 07:04 outputs with the new outputs. In `--partial` mode it uses `_partial` as the new side.
  - Compared: ROC-AUC per model; R60 verdict, difference, splits won, p and CI; the charge effect; and the R59-4 rows of CMoNet (Mean).
- **Inventory:** the expected run set also covers `jobs_fill_B.tsv` and `bench_other_jobs/jobs.tsv`, and adds rf, ungrouped_bench and time_bench to the design.

### Note: groups in ungrouped training
The stage B ungrouped runs, both CMoNet and the benchmarks, use the CrystalNets `groups_2676` file in training (loss group weights). The v3 ungrouped runs used one group per structure (`split_assignment_nogroup.csv`). Material-level evaluation uses `groups_2676` in both.

The "Not done" items above that are covered by instruction 25 are superseded: ungrouped / time benchmarks, Descriptor RF and the R49 bootstrap. 2-2b, R37, v2_vs_v3 and the figures are still not done.

## Instruction 26: R33 2-2b and micro-batch counts

### `R33_lnysc/r33_lnysc_B.py`: R33 2-2b
This is the 2-2 part of v3 `R33_oms/r33_analyze.py`. It compares two variants:
- **(b)** `runs/R33_lnysc/{best_none,abl_graphonly}_lnysc_f{k}_s{s}`: Ln/Y/Sc removed from train, val and test. Folds: `stageB_input/split_lnysc`.
- **(a)** the stage B group runs with Ln/Y/Sc removed from the test set only.

Details:
- **Ln/Y/Sc list:** `split_lnysc/lnysc_structures_2674.txt` (281 structures). The script checks it against 'Metal Types' and stops if they differ.
- **Test sets:** the (b) test set must equal the (a) test set; the script asserts this, as v3 did.
- **Score:** log10_KH_pred, hydrophilic if ≥ −3. v3 used y_pred_proba ≥ 0.5.
- **Test:** Nadeau–Bengio corrected t on the split-wise seed means, over the splits where both (a) and (b) have all 3 seeds.
- **Missing runs:** the output says "계산 불가 (runs missing)".
- **Earlier text:** this supersedes the "2-2b not computable" notes above.

### `hyperparameter_tuning/`: micro-batch counts
- COMPLETE trials are counted per study by micro batch. A batch-256 trial with grad_accum 2/4/8 has micro batch 128/64/32. The script reads the user_attrs `grad_accum` / `micro_batch` with optuna.
- It reads `study.db` and `r28_fill/study.db` from temporary copies in `hyperparameter_tuning/`, removed afterwards. The live databases are never opened.
- Output: `fill_micro_batch_counts.csv`, the matching columns in `fill_summary.csv`, and the BatchNorm note in `hyperparameter_tuning.md`.
