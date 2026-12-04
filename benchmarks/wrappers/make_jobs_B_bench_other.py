#!/usr/bin/env python3
"""Stage B extra benchmarks (queue file stageB/bench_other_jobs/jobs.tsv, appended, never rewritten).
Same queue format, commands, settings, disk_log call and OOM handling (none in the command; queue retry only) as
make_jobs_B_final.py bench(); only the splits, data folders and result folders differ:
  ungrouped (Figure 4; stageB_input/split_other/ungrouped/split_fold{k}.json), seeds 22/32/42:
    CGCNN    params_final2/tuneB_C_cgcnn_f{k}.json for ungrouped fold k (v3/paper: ungrouped fold k used the group-split
             fold-k CGCNN params)                                  -> runs/ungrouped_bench/cgcnn/cgcnn_f{k}_s{s}
    MOFormer original settings, data/bench_other/moformer/ungrouped_fold{k} -> runs/ungrouped_bench/moformer/moformer_f{k}_s{s}
    PMT      original settings, data/bench_other/pmt_src/ungrouped_fold{k}  -> runs/ungrouped_bench/pmt/pmt_f{k}_s{s}
  time (R49; stageB_input/split_other/time/split_time.json), seeds 22/32/42:
    CGCNN    params_final2/tuneB_C_cgcnn_f0.json (v3 R49: fold-0 params) -> runs/time_bench/cgcnn/cgcnn_time_s{s}
    PMT      original settings, data/bench_other/pmt_src/time            -> runs/time_bench/pmt/pmt_time_s{s}
Group file (training weights and material ids) = CrystalNets groups_2676, as the stage B CMoNet ungrouped/time runs.
PMT checkpoints: stageB/bench_other_jobs/pmt_checkpoints (kept apart from stageB/pmt_checkpoints, same run names there).
A job is added only if its params exist (CGCNN: skipped until params_final2 has the fold) and its run folder does not
exist; jobs already in jobs.tsv are not added again. Usage: make_jobs_B_bench_other.py add"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
PY = ROOT / 'envs/ysh_charge/bin/python'; PYP = ROOT / 'envs/ysh_pmt3/bin/python'
PF2, RV = B / 'params_final2', B / 'runs'
J = B / 'bench_other_jobs'; Q = J / 'jobs.tsv'; QL = J / 'queue_logs'; CK = J / 'pmt_checkpoints'
TGT, GRP = B / 'data/target_v3.csv', I / 'grouping_cn/groups_2676/split_assignment_new.csv'
D = B / 'data/bench_other'; SO = I / 'split_other'
SEEDS, FOLDS = (22, 32, 42), range(5)
CV5 = ROOT / 'cv5_work'; BEN = CV5 / 'MEFNet_classifier/3_Benchmark'
DL = f'{PY} -I {B}/code/disk_log.py {B} {QL}'
SPLITS = {**{('ungrouped', k): SO / f'ungrouped/split_fold{k}.json' for k in FOLDS}, ('time', None): SO / 'time/split_time.json'}


def cgcnn(exp, k, s, pk):
    src = PF2 / f'tuneB_C_cgcnn_f{pk}.json'
    if not src.exists():
        return None
    bp = json.loads(src.read_text())['best_params']
    hp = ' '.join(f'--{x} {bp[x]}' for x in ('lr', 'weight_decay', 'batch_size', 'atom_fea_len', 'n_conv', 'h_fea_len', 'n_h'))
    run = f'cgcnn_f{k}_s{s}' if exp == 'ungrouped' else f'cgcnn_time_s{s}'; rd = RV / f'{exp}_bench/cgcnn'
    cmd = (f'{PY} -I {B}/code/cgcnn_reg_B.py --run_name {run} --seed {s} --data_root {B}/data/cgcnn_root '
           f'--graph_cache {B}/data/cgcnn_root/_graph_cache --result_dir {rd} --max_epochs 300 --patience 30 {hp} '
           f'--split_file {SPLITS[exp, k]} --group_file {GRP} --target_file {TGT} --loss smoothl1 --target_norm none'
           f' && {DL} {exp}_bench_{run}')
    return (f'Bo_{exp}_{run}', 1, 1, BEN / '1_CGCNN', rd / run / 'test_predictions.csv', '-', cmd), rd / run


def moformer(k, s):
    run = f'moformer_f{k}_s{s}'; rd = RV / 'ungrouped_bench/moformer'
    cmd = (f'PYTHONPATH=MOFormer {PY} {B}/code/moformer_reg_B.py --run_name {run} --seed {s} --data_dir {D}/moformer/ungrouped_fold{k} '
           f'--group_file {GRP} --result_dir {rd} --vocab_path MOFormer/tokenizer/vocab_full.txt '
           f'--pretrained MOFormer/ckpt/pretraining/model_transformer_14.pth --lr 0.01 --weight_decay 1e-06 --batch_size 64 '
           f'--dropout 0.1 --backbone_lr_mult 0.005 --max_epochs 200 --patience 10 && {DL} ungrouped_bench_{run}')
    return (f'Bo_ungrouped_{run}', 1, 1, BEN / '2_MOFormer', rd / run / 'test_predictions.csv', '-', cmd), rd / run


def pmt(exp, k, s):
    name = f'ungrouped_fold{k}' if exp == 'ungrouped' else 'time'
    run = f'pmt_f{k}_s{s}' if exp == 'ungrouped' else f'pmt_time_s{s}'; rd = RV / f'{exp}_bench/pmt'; ck = CK / exp
    com = f'--run_name {run} --seed {s} --root_dataset {D}/pmt/{name} --group_file {GRP} --log_dir {ck} --result_dir {rd}'
    cmd = (f'rm -rf {ck}/{run} {rd}/{run} && {PYP} {B}/code/pmt_reg_B.py train {com} --src_dataset {D}/pmt_src/{name} '
           f'--load_path {BEN}/3_PMTransformer/pretrained_model/pmtransformer.ckpt && '
           f'{PYP} {B}/code/pmt_reg_B.py predict {com} && {PYP} {B}/code/pmt_reg_B.py slim {com}'
           + (' --verify' if (exp, k, s) == ('ungrouped', 0, 22) else '') + f' && {DL} {exp}_bench_{run}')
    return (f'Bo_{exp}_{run}', 1, 2, REV / 'code/pmt', rd / run / 'results.json', '-', cmd), rd / run


def add():
    for p in SPLITS.values():
        assert p.exists(), p
    for k in FOLDS:
        assert (D / f'pmt_src/ungrouped_fold{k}/test_hydrophobicity.json').exists() and (D / f'moformer/ungrouped_fold{k}/id_map.csv').exists(), \
            'run make_bench_data_B_other.py first'
    assert (D / 'pmt_src/time/test_hydrophobicity.json').exists()
    have = {l.split('\t')[0] for l in open(Q)} if Q.exists() else set()
    rows, skipped = [], []
    for k in FOLDS:
        for s in SEEDS:
            r = cgcnn('ungrouped', k, s, k)
            (rows.append(r) if r else skipped.append(f'ungrouped cgcnn f{k} s{s} (no params_final2/tuneB_C_cgcnn_f{k}.json)'))
    rows += [moformer(k, s) for k in FOLDS for s in SEEDS]
    rows += [pmt('ungrouped', k, s) for k in FOLDS for s in SEEDS]
    for s in SEEDS:
        r = cgcnn('time', None, s, 0)
        (rows.append(r) if r else skipped.append(f'time cgcnn s{s} (no params_final2/tuneB_C_cgcnn_f0.json)'))
    rows += [pmt('time', None, s) for s in SEEDS]
    new = []
    for r, d in rows:
        if r[0] in have:
            continue
        if d.exists():
            skipped.append(f'{r[0]} (run folder {d} exists; never overwritten)'); continue
        new.append(r)
    J.mkdir(parents=True, exist_ok=True)
    with open(Q, 'a') as f:
        for r in new:
            f.write('\t'.join(map(str, r)) + '\n')
    for x in skipped:
        print('skipped:', x)
    print(len(new), 'jobs added ->', Q, f'(total {len(have) + len(new)})')


if __name__ == '__main__':
    assert sys.argv[1:] == ['add']
    add()
