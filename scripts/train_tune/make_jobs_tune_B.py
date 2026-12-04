#!/usr/bin/env python3
"""Instruction 20 (R59-1): job list of the stage B regression tuning: 7 CMoNet tuning groups x 5 folds + CGCNN x 5 folds
= 40 Optuna studies (100 trials each, TPE seed 42; CMoNet max_epochs 100 / patience 10, CGCNN 150 / 20 as the paper tuning).
Groups as instruction 11 (Graph only uses the w/o grid study, Grid only the w/o graph study, w/o volume the Mean study;
instruction 20 supplement): T1 Mean (none), T2 GCCA, T3 Gate, T4 w/o grid (gate --no_grid), T5 w/o graph (none --no_graph),
T6 w/o charge (none --no_charge), T7 Graph only w/o charge (gate --no_grid --no_volume --no_charge), C CGCNN.
Data: split_v2keep_cn cv5 fold k, norm_v2keep_cn/cv5_fold{k}.json, stageB/data (graphs_v3_all, labels_v3, target_v3,
cgcnn_root), grids_v3_all, CrystalNets groups_2676. Order: longest groups first (T1, T6, C, T3, T2, T7, T5, T4), fold-wise.
Each job: study -> stageB/studies/<name>/ (best_params.json = done file), then disk_log.py.
OOM: see code/oom_common.py (instruction 20 supplement 2). Supplement 3: T1/T2/T3 slots 1; a file RESUME in the study
folder (written by oom_monitor.py or by hand) also makes the retry resume the stored study.
Usage: make_jobs_tune_B.py SLOTS   (1 = one study per GPU, 2 = two)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
PY = _P(_os.environ.get('CMONET_PY_YSH_CHARGE', __import__('sys').executable)); ST = B / 'studies'; Q = B / 'queue_logs_tune'
slots = int(sys.argv[1])
G = [('T1_none', '--fusion_type none'), ('T6_nochg_mean', '--fusion_type none --no_charge'), ('C_cgcnn', None),
     ('T3_gate', '--fusion_type gate'), ('T2_gcca', '--fusion_type gcca'),
     ('T7_graphonly_nochg', '--fusion_type gate --no_grid --no_volume --no_charge'),
     ('T5_nograph', '--fusion_type none --no_graph'), ('T4_nogrid', '--fusion_type gate --no_grid')]
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
rows = []
for k in range(5):
    for g, flags in G:
        name = f'tuneB_{g}_f{k}'; out = ST / name; sp = I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json'
        if flags is None:
            cmd = (f'{PY} {B}/code/tune_cgcnn_reg_fold.py --output {out} --n_trials 100 --seed 42 --train_seed 42 --max_epochs 150 '
                   f'--patience 20 --data_root {B}/data/cgcnn_root --graph_cache {B}/data/cgcnn_root/_graph_cache --split_file {sp} '
                   f'--group_file {GRP} --target_file {B}/data/target_v3.csv --num_workers 4 --storage sqlite:///{out}/study.db')
        else:
            cmd = (f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} {B}/code/tune_reg_fold.py {flags} --study_name {name} '
                   f'--output {out} --storage sqlite:///{out}/study.db --n_trials 100 --seed 42 --max_epochs 100 --patience 10 '
                   f'--split_file {sp} --group_file {GRP} --label_file {B}/data/labels_v3.csv --target_file {B}/data/target_v3.csv '
                   f'--graph_dir {B}/data/graphs_v3_all --grid_dir {I}/grids_v3_all --grid_format fixed05 --norm_stats_file {I}/norm_v2keep_cn/cv5_fold{k}.json')
        # instruction 20 supplement 2: a study that exited with 75 (> 10 OOM trials, file OOM10) is resumed on its retry,
        # which gpu_queue3d runs on a whole GPU (retry rule); otherwise a fresh study
        cmd = (f'if [ -f {out}/OOM10 ] || [ -f {out}/RESUME ]; then {cmd} --resume >> {out}.log 2>&1; else rm -rf {out} && mkdir -p {out} && {cmd} > {out}.log 2>&1; fi'
               f' && {PY} -I {B}/code/disk_log.py {B} {Q} {name}')
        sl = 1 if g in ('T1_none', 'T2_gcca', 'T3_gate') else slots   # supplement 3: CMoNet Mean/GCCA/Gate one per GPU
        rows.append((name, sl, 1, B / 'code', out / 'best_params.json', '-', cmd))
for r in rows:
    assert not Path(r[4]).exists(), r[4]
order = sorted(range(len(rows)), key=lambda j: (j % len(G), j // len(G)))   # group-major (longest groups first), folds inside
with open(B / 'jobs_tune_B.tsv', 'w') as f:
    for j in order:
        f.write('\t'.join(map(str, rows[j])) + '\n')
print(len(rows), 'jobs, slots', slots)
