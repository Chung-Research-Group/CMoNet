# R33 2-2b for stage B: Ln/Y/Sc excluded from train, val and test

## How the jobs are built
- The job builder is `stageB/code/make_jobs_B_lnysc.py add`. It appends to `jobs.tsv` and only adds new jobs. Run it again after more `params_final2` files exist.
  - It is the stage B equivalent of the R33_lnysc block in `revision/code/make_jobs_v3_final.py`.
- **Models.**
  - `best_none` (CMoNet Mean): `--fusion_type none`, params from `params_final2/tuneB_T1_none_f{k}.json`.
  - `abl_graphonly` (Graph only): `--fusion_type gate --no_grid --no_volume`, params from `params_final2/tuneB_T4_nogrid_f{k}.json`.
  - Seeds are 22, 32 and 42.
- **Inputs.**
  - Folds: `stageB_input/split_lnysc/split_fold{k}.json` (see the README there).
  - Grid normalisation: `stageB_input/norm_lnysc/lnysc_fold{k}.json`.
- **Params files.** `params/{name}_lnysc_fold{k}.json` holds the `params_final2` best_params, unchanged. n_strong and n_weak are recomputed on the Ln/Y/Sc-free train set.
- **Command.** The same as `make_jobs_B_final2.job()`: train_reg_B.py inside oom_accum_retry.py (OOM log `oom_log/`), then disk_log.py with the STOP dir `stageB/queue_logs_fill`.
- **Runs.** `stageB/runs/R33_lnysc/{name}_lnysc_f{k}_s{seed}`. An existing run dir is never overwritten or queued again.

## Status on 2026-11-27
- 12 jobs are queued: best_none for folds 0, 1, 3 and 4.
- Not queued yet, because their `params_final2` file does not exist:
  - best_none fold 2 (T1_none_f2).
  - abl_graphonly folds 0–4 (T4_nogrid_f0–f4).
- When everything is available there will be 30 jobs.

## Which analysis these runs feed
Analysis 2-2b of `revision/results_revision_v3/R33_oms/r33_analyze.py`: "(b) Ln/Y/Sc removed from train, val and test".

- It is compared with (a): the stage B group cv5 runs `stageB/runs/group/{best_none,abl_graphonly}_f{k}_s{s}`, evaluated with the Ln/Y/Sc structures removed from the test set only.
- The comparison uses a Nadeau–Bengio test on split-wise seed means.
- The test sets of (a) and (b) are identical.

The v3 script works on classification output (`y_pred_proba`, threshold 0.5). For stage B the score is `log10_KH_pred`, and a structure is called hydrophilic when the score is ≥ −3.
