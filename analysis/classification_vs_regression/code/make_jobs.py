#!/usr/bin/env python3
"""Instruction 35: instr35/jobs.tsv for gpu_runner.py. Data = v3 2,674 noOMS (stage B inputs, read only), split_v2keep_cn cv5.
  tuning   : 35 CMoNet studies (7 kinds x 5 splits, as revision/jobs_queue_v3_tune.tsv: TPE seed 42, 100 COMPLETE trials,
             100 epochs, patience 10) + 5 CGCNN studies (as MEFNet_package tune_cgcnn: 150 epochs, patience 20; user 12/01)
  MOFormer : package train_moformer.py, stored classification settings, data instr35/data/moformer (no tuning)
  final    : 10 CMoNet models x 5 splits x seeds 22/32/42 (300 epochs, patience 30; Config defaults) + CGCNN (300/30);
             params from the study (make_params.py; study sharing of make_jobs_v3_final.py); waits for the study
  PMT      : revision/code/pmt train_pmt.py + predict_pmt.py (R05 procedure, 2 GPUs), last"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import json
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
H = legacy('revision/stageB_final_gcca/instr35'); C = H / 'code'
PY = ROOT / 'envs/ysh_charge/bin/python'; PMTPY = ROOT / 'envs/ysh_pmt3/bin/python'
SPLIT = lambda k: I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'; LAB = B / 'data/labels_v3.csv'
GRAPH = B / 'data/graphs_v3_all'; GRID = I / 'grids_v3_all'; NORM = lambda k: I / f'norm_v2keep_cn/cv5_fold{k}.json'
ST = H / 'tuning/studies'; RUNS = H / 'runs'; PAR = H / 'params'; OOM = H / 'oom_log'
CC = json.loads((H / 'data/class_counts.json').read_text())
ENV = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'
STUDY = {'T1_none': '--fusion_type none', 'T5_nograph': '--fusion_type none --no_graph', 'T2_gcca': '--fusion_type gcca',
         'T3_gate': '--fusion_type gate', 'T6_nochg_mean': '--fusion_type none --no_charge',
         'T4_nogrid': '--fusion_type gate --no_grid', 'T7_graphonly_nochg': '--fusion_type gate --no_grid --no_volume --no_charge'}
MODELS = {'best_gcca': ('--fusion_type gcca', 'T2_gcca'), 'best_none': ('--fusion_type none', 'T1_none'),
          'best_gate': ('--fusion_type gate', 'T3_gate'), 'abl_novol_mean': ('--fusion_type none --no_volume', 'T1_none'),
          'abl_nochg_mean': ('--fusion_type none --no_charge', 'T6_nochg_mean'), 'abl_nogrid': ('--fusion_type gate --no_grid', 'T4_nogrid'),
          'abl_graphonly': ('--fusion_type gate --no_grid --no_volume', 'T4_nogrid'),
          'abl_graphonly_nochg': ('--fusion_type gate --no_grid --no_volume --no_charge', 'T7_graphonly_nochg'),
          'abl_nograph': ('--fusion_type none --no_graph', 'T5_nograph'), 'abl_gridonly': ('--fusion_type none --no_graph --no_volume', 'T5_nograph')}
SEEDS = (22, 32, 42); J = []
add = lambda name, ngpu, cwd, wait, cmd: J.append('\t'.join([name, str(ngpu), str(cwd), wait, cmd]))
for t, fl in STUDY.items():
    for k in range(5):
        n = f'tune_{t}_f{k}'; o = ST / n
        add(n, 1, C, '-', f'rm -rf {o} && mkdir -p {o} && {ENV} {PY} {C}/tune_cls_fold.py {fl} --study_name {n} --output {o} '
            f'--storage sqlite:///{o}/study.db --n_trials 100 --n_complete 100 --seed 42 --max_epochs 100 --patience 10 '
            f'--split_file {SPLIT(k)} --group_file {GRP} --label_file {LAB} --graph_dir {GRAPH} --grid_dir {GRID} '
            f'--grid_format fixed05 --norm_stats_file {NORM(k)} --n_strong {CC[str(k)]["n_strong"]} --n_weak {CC[str(k)]["n_weak"]} '
            f'> {o}.log 2>&1')
for k in range(5):
    n = f'tune_C_cgcnn_f{k}'; o = ST / n
    add(n, 1, C, '-', f'rm -rf {o} && mkdir -p {o} && {PY} {C}/cgcnn_tune_cls.py --output {o} --n_trials 100 --n_complete 100 '
        f'--seed 42 --train_seed 42 --max_epochs 150 --patience 20 --data_root {B}/data/cgcnn_root '
        f'--graph_cache {B}/data/cgcnn_root/_graph_cache --split_file {SPLIT(k)} --group_file {GRP} --num_workers 4 '
        f'--storage sqlite:///{o}/study.db > {o}.log 2>&1')
MOF = ROOT / 'cv5_work/MEFNet_classifier/3_Benchmark/2_MOFormer'
for k in range(5):
    for s in SEEDS:
        r = f'moformer_f{k}_s{s}'
        add(r, 1, MOF, '-', f'PYTHONPATH=MOFormer {PY} {ROOT}/MEFNet_package/code/5_benchmarks/moformer/train_moformer.py --run_name {r} '
            f'--seed {s} --data_dir {H}/data/moformer/fold{k} --group_file {GRP} --result_dir {RUNS} '
            '--vocab_path MOFormer/tokenizer/vocab_full.txt --pretrained MOFormer/ckpt/pretraining/model_transformer_14.pth '
            '--lr 0.01 --weight_decay 1e-06 --batch_size 64 --dropout 0.1 --backbone_lr_mult 0.005 --max_epochs 200 --patience 10')
for k in range(5):
    for m, (fl, t) in MODELS.items():
        st = ST / f'tune_{t}_f{k}'; pf = PAR / f'{m}_fold{k}.json'
        for s in SEEDS:
            r = f'{m}_f{k}_s{s}'
            add(r, 1, C, f'{st}/best_params.json|tune_{t}_f{k}',
                f'{PY} {C}/make_params.py cmonet {st} {k} {pf} && {PY} {C}/oom_accum_retry_cls.py {pf} {RUNS}/{r} {OOM}/{r}.json -- '
                f'{ENV} {PY} {C}/train_cls.py --run_name {r} --seed {s} {fl} --params_json {pf} --label_file {LAB} '
                f'--graph_dir {GRAPH} --grid_dir {GRID} --grid_format fixed05 --norm_stats_file {NORM(k)} --split_file {SPLIT(k)} '
                f'--group_file {GRP} --result_dir {RUNS}')
    st = ST / f'tune_C_cgcnn_f{k}'; pf = PAR / f'cgcnn_fold{k}.json'
    for s in SEEDS:
        r = f'cgcnn_f{k}_s{s}'
        add(r, 1, C, f'{st}/best_params.json|tune_C_cgcnn_f{k}',
            f'{PY} {C}/make_params.py cgcnn {st} {pf} && {PY} {C}/run_cgcnn_final.py {pf} -- --run_name {r} --seed {s} '
            f'--data_root {B}/data/cgcnn_root --graph_cache {B}/data/cgcnn_root/_graph_cache --split_file {SPLIT(k)} '
            f'--group_file {GRP} --result_dir {RUNS} --max_epochs 300 --patience 30')
PC = H / 'pmt_checkpoints'
for k in range(5):
    for s in SEEDS:
        r = f'pmt_f{k}_s{s}'
        a = (f'--run_name {r} --seed {s} --root_dataset {H}/data/pmt/fold{k} --group_file {GRP} --log_dir {PC} --result_dir {RUNS}')
        add(r, 2, REV / 'code/pmt', '-', f'rm -rf {PC}/{r} {RUNS}/{r} && {PMTPY} train_pmt.py {a} '
            f'--load_path {ROOT}/cv5_work/MEFNet_classifier/3_Benchmark/3_PMTransformer/pretrained_model/pmtransformer.ckpt && '
            f'PYTHONPATH=. {PMTPY} predict_pmt.py {a} && cp {PC}/{r}/val_epochs.csv {RUNS}/{r}/val_epochs.csv && '
            f'cp $(ls -d {PC}/{r}/*/version_0)/hparams.yaml {RUNS}/{r}/hparams.yaml && find {PC}/{r} -type f -name "*.ckpt" -delete')
(H / 'jobs.tsv').write_text('\n'.join(J) + '\n'); print(len(J), 'jobs')
