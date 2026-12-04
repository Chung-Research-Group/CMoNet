# Stage B extra benchmarks: ungrouped folds, time split, Descriptor RF

Prepared on 2026-11-27. No GPU was used. Every python call ran with `CUDA_VISIBLE_DEVICES=""`.

This folder covers the benchmark rows of the v3 paper tables that were not yet in stage B:
- Figure 4, ungrouped: CGCNN, MOFormer and PMTransformer.
- R49, time split: CGCNN, PMTransformer and Descriptor RF.
- Table 1, group cv5: Descriptor RF.

All of them use log10 K_H regression on the v3 noOMS set of 2,674 structures.

## 1. Inputs: `code/make_bench_data_B_other.py` → `data/bench_other/`

The construction is the same as `make_bench_data_B.py`. Only the split files and the output folders differ. The PMT files are symlinks to the paper PMT files or to `stageB_input/features_65/pmt_prepared/total`. The MOFormer csv files hold the MOFid-v1 string and the label, plus `id_map.csv`.

| folder | train / val / test (PMT) | MOFormer train / val / test |
|---|---|---|
| `pmt_src/ungrouped_fold0` + `moformer/ungrouped_fold0` | 1871 / 267 / 535 | 1588 / 234 / 448 |
| `ungrouped_fold1` | 1871 / 268 / 534 | 1587 / 221 / 462 |
| `ungrouped_fold2` | 1871 / 268 / 534 | 1577 / 233 / 460 |
| `ungrouped_fold3` | 1871 / 267 / 535 | 1590 / 230 / 450 |
| `ungrouped_fold4` | 1870 / 268 / 535 | 1598 / 222 / 450 |
| `pmt_src/time` (PMT only) | 1770 / 251 / 591 | — |

- PMT leaves out `2017[Al][fon]3[ASR]7`, the same as the paper and `make_bench_data_B.py`: it has no PMT files.
- MOFormer leaves out the structures without a MOFid (same rule).
- The counts are in `data/bench_other/bench_other_data_summary.json`.
- `pmt_reg_B.py train` creates the PMT root folders `data/bench_other/pmt/<name>` at run time.

## 2. Jobs: `code/make_jobs_B_bench_other.py add` → `jobs.tsv`

### Format
- The queue format matches `make_jobs_B_final.py` `bench()`: name, 1, slots, cwd, done file, '-', command. The commands and settings also match it exactly.
- Seeds are 22, 32 and 42. PMT runs use 2 GPUs per run.
- Each job ends with the same `disk_log.py` call.
- OOM handling is the same as `bench()`: the command has none, and only the queue's own retry applies.

### Rules
- The builder only appends. A job already in `jobs.tsv` is not added again.
- A job whose run folder already exists is skipped. Existing runs are never overwritten.
- A CGCNN job is skipped while its `params_final2/tuneB_C_cgcnn_f{k}.json` is missing.
- When the CGCNN re-tuning finishes, run `make_jobs_B_bench_other.py add` again to append the 18 CGCNN jobs.

| model | split | params | runs → result dir | jobs now |
|---|---|---|---|---|
| CGCNN | ungrouped fold k | `params_final2/tuneB_C_cgcnn_f{k}.json` | `runs/ungrouped_bench/cgcnn/cgcnn_f{k}_s{s}` | 0 of 15 (params_final2 still empty) |
| MOFormer | ungrouped fold k | original settings (lr 0.01, wd 1e-6, batch 64, dropout 0.1, backbone ×0.005, 200 ep / patience 10) | `runs/ungrouped_bench/moformer/moformer_f{k}_s{s}` | 15 |
| PMTransformer | ungrouped fold k | original settings (`pmt_reg_B.py` defaults) | `runs/ungrouped_bench/pmt/pmt_f{k}_s{s}` | 15 |
| CGCNN | time | `params_final2/tuneB_C_cgcnn_f0.json` | `runs/time_bench/cgcnn/cgcnn_time_s{s}` | 0 of 3 |
| PMTransformer | time | original settings | `runs/time_bench/pmt/pmt_time_s{s}` | 3 |

Total now: 33 jobs. The total will be 51 once the CGCNN parameters exist.

### Choices
- **CGCNN parameters for the ungrouped folds:** ungrouped fold k uses the group-cv5 fold-k parameters. The paper and v3 did the same: `pkg_v3/results/ungrouped/configs/params_fold/cgcnn_fold{k}.json` is identical to `results/nested/configs/params_fold/cgcnn_fold{k}.json`, and the MEFNet package README says the ungrouped split takes the hyperparameters of the group split with the same number.
- **CGCNN parameters for the time split:** the fold-0 parameters, as v3 R49 did (`code/make_jobs_instr8.py`, `cgcnn_fold0`).
- **Group file:** CrystalNets `groups_2676` is used for both the training weights and the material ids. The stage B CMoNet ungrouped and time runs use the same file. In v3 the ungrouped runs trained with `split_assignment_nogroup.csv` (one group per structure), and their materials were evaluated afterwards with the CrystalNets groups. We follow the stage B comparator here, so the benchmark and CMoNet rows are trained the same way.
- **PMT checkpoints:** they go to `bench_other_jobs/pmt_checkpoints/{ungrouped,time}`. This keeps them apart from `stageB/pmt_checkpoints`, which holds group runs with the same run names (`pmt_f{k}_s{s}`). The `rm -rf` at the start of a job therefore cannot touch group-cv5 files.
- **PMT `--verify`:** only `ungrouped pmt_f0_s22` uses it, as `bench()` does for `(0, 22)`.

### Running the queue
- Run it with the queue directory `bench_other_jobs/queue_logs`. The disk_log `STOP` is written there when free disk drops below 10 GB.
- `pmt_reg_B.py slim` is unchanged existing code. It writes its low-disk or verify-failure `STOP` to `stageB/queue_logs_final`.
- PMT weights take about 330 MB per run, so about 6 GB for 18 runs, plus about 1 GB of transient checkpoints per running job. Free disk at preparation time was 31 GB.

### Smoke tests
These were run on the CPU for 1 epoch, with output in `bench_other_jobs/smoke/`:
- `cgcnn_reg_B.py` on the time split ran end to end.
- `moformer_reg_B.py` on `ungrouped_fold0` (1588 / 234 / 448) ran end to end.
- PMT was not smoke-tested, because it needs GPUs. Its data follow `make_bench_data_B.py` exactly.

## 3. Descriptor RF regression: `code/rf_reg_B.py`, run on the CPU

### Features
The features are the same as the paper (`pi_v2/scripts/descriptor_baseline.py`; the R49 code uses the identical procedure). There are 60 columns:
- the 6 Zeo++ descriptors
- a one-hot of the 25 most common metals, plus an Ln/Y/Sc flag
- 12 element or pattern counts from the MOFid-v1 linker SMILES, plus a "no MOFid" flag
- a one-hot of the 15 most common topologies

Source of the features:
- The descriptors for all 2,674 structures, including the 65 added, are already in the v3 bundle table `stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv`. Nothing had to be computed.
- On the 2,609 common structures, every column used is identical to the paper's `fig1_data.csv` (max |diff| 0; 0 string differences).
- The top-25 metal and top-15 topology lists are counted on the 2,674 structures (the paper counted them on its 2,611).
- Saved as `stageB/rf/descriptor_features_2674.csv`.

### Model
- `RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features='sqrt')`. These are the paper's classifier settings without tuning, as in the paper.
- `max_features='sqrt'` is set explicitly. It was the classifier default; the regressor default would be 1.0.
- The model is trained on train+val, as in the paper. The target is raw log10 K_H.

### Weights
- `sample_weight` is 1/n per (CrystalNets group, label) unit of train+val (`regA_common.group_weights`).
- The paper multiplied this group weight by a class weight. The class weight is dropped, as for every stage B regression model.

### Seeds and evaluation
- Seeds are 22, 32 and 42. The paper RF used `random_state` 0, 1 and 2; the seeds here follow the instruction.
- Scores are evaluated with `regA_common.evaluate_frame`: material = (group_id, label), with the mean prediction. A material is hydrophilic if its predicted log10 K_H is ≥ −3.

### Output
- Per run: `test_predictions.csv` and `results.json`, under `runs/rf/rf_f{k}_s{s}` (group cv5, `split_v2keep_cn/cv5_folds`) and `runs/time_bench/rf/rf_time_s{s}`.
- Summary: `stageB/rf/rf_runs.csv`. Log: `stageB/rf/rf_run.log`.

### Results: test material ROC-AUC

| split | s22 | s32 | s42 | fold mean |
|---|---|---|---|---|
| group cv5 fold 0 | 0.8140 | 0.8137 | 0.8140 | 0.8139 |
| fold 1 | 0.7959 | 0.7974 | 0.7972 | 0.7969 |
| fold 2 | 0.7457 | 0.7479 | 0.7538 | 0.7491 |
| fold 3 | 0.8066 | 0.8060 | 0.8039 | 0.8055 |
| fold 4 | 0.7743 | 0.7680 | 0.7707 | 0.7710 |
| **group cv5, mean ± SD of the 15 runs** | | | | **0.7873 ± 0.0248** |
| time split (454 materials) | 0.7171 | 0.7163 | 0.7156 | **0.7163 ± 0.0008** |

For reference, the paper classification RF scored 0.789 on group cv5 (R38/pi_v2) and 0.721 on the time split (R49).
