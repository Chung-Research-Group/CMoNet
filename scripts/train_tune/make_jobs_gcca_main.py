#!/usr/bin/env python3
"""Instruction 28 (main model -> CMoNet GCCA): queue gcca_main/jobs.tsv (appended, never rewritten).
Order (priority = line order): 5 tuning jobs T8_nochg_gcca (tune_gcca_abl_B.py; each appends its 15 training jobs when done),
then GCCA runs that replace the Mean runs with the same split / seed / data / setting (params of the GCCA study T2 instead of
T1, '--fusion_type gcca' instead of 'none', everything else as make_jobs_B_final2.py / make_jobs_B_lnysc.py):
  group abl_novol_gcca (w/o volume uses the main-model study, as abl_novol_mean uses T1), ungrouped, time, R33 with OMS,
  R33 2-2b (Ln/Y/Sc); then abl_nochg_gcca (T8 study; added only after its params exist).
R48 has no Mean run (Graph only only) -> nothing. Training: train_reg_B.py in oom_accum_retry.py (OOM -> batch/2 x 2),
disk_log.py (STOP dir gcca_main/queue_logs). A job is never written for an existing run dir.
Usage: make_jobs_gcca_main.py add"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
PY = ROOT / 'envs/ysh_charge/bin/python'; ENV = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'
TR = B / 'code/train_reg_B.py'; G = B / 'gcca_main'
PF2, PFN, PE, RV, OL, QL, Q = B / 'params_final2', G / 'params_final', G / 'params_exp', B / 'runs', G / 'oom_log', G / 'queue_logs', G / 'jobs.tsv'
LAB, TGT, GD, GRID = B / 'data/labels_v3.csv', B / 'data/target_v3.csv', B / 'data/graphs_v3_all', I / 'grids_v3_all'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
CV, NCV = I / 'split_v2keep_cn/cv5_folds', I / 'norm_v2keep_cn'
SEEDS, FOLDS = (22, 32, 42), range(5)
lab = {l.split(',')[0]: int(l.split(',')[1]) for l in open(LAB).read().split('\n')[1:] if l}
W = I / 'features_withOMS_add'; LABW = W / 'labels_withOMS_reg_5126.csv'
lab.update({l.split(',')[0]: int(l.split(',')[1]) for l in open(LABW).read().split('\n')[1:] if l})
GC = '--fusion_type gcca'


def params(out, study, sf):
    src = (PFN if 'T8_' in study else PF2) / f'{study}.json'
    if not src.exists():
        return None
    fp = json.loads(src.read_text()); tr = json.loads(Path(sf).read_text())['train']; s = sum(lab[m] for m in tr)
    d = {'fixed_params': {'n_strong': s, 'n_weak': len(tr) - s}, 'best_params': fp['best_params'], 'source': str(src), 'split_file': str(sf)}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        assert json.loads(out.read_text()) == d, out
    else:
        out.write_text(json.dumps(d, indent=2))
    return out


def job(exp, run, s, flags, pf, sf, ns, gdir=GD, labf=LAB, tgt=TGT, grid=GRID, grp=GRP):
    rd = RV / exp
    cmd = (f'{ENV} {PY} {TR} --run_name {run} --seed {s} {flags} --params_json {pf} --label_file {labf} --target_file {tgt} '
           f'--graph_dir {gdir} --grid_dir {grid} --grid_format fixed05 --norm_stats_file {ns} --split_file {sf} '
           f'--group_file {grp} --result_dir {rd}')
    cmd = f'{PY} {B}/code/oom_accum_retry.py {pf} {rd / run} {OL}/{run}.json -- {cmd} && {PY} -I {B}/code/disk_log.py {B} {QL} {run}'
    return (f'G_{exp}_{run}', 1, 1, REV / 'code', rd / run / 'test_predictions.csv', '-', cmd), rd / run


def rows():
    out = []
    for k in FOLDS:   # 1. tuning of the fusion ablation w/o charge (GCCA)
        n = f'tuneB_T8_nochg_gcca_f{k}'
        out.append(((f'T_{n}', 1, 1, B / 'code', PFN / f'{n}.json', '-',
                     f'{PY} {B}/code/tune_gcca_abl_B.py T8_nochg_gcca {k} > {B}/studies/{n}.log 2>&1 && {PY} -I {B}/code/disk_log.py {B} {QL} {n}'),
                    None))
    for k in FOLDS:   # group w/o volume (GCCA), params T2 fold k
        sf = CV / f'split_fold{k}.json'; pf = params(PE / f'group/abl_novol_gcca_fold{k}.json', f'tuneB_T2_gcca_f{k}', sf)
        out += [job('group', f'abl_novol_gcca_f{k}_s{s}', s, GC + ' --no_volume', pf, sf, NCV / f'cv5_fold{k}.json') for s in SEEDS]
    U = I / 'split_other/ungrouped'
    for k in FOLDS:
        sf = U / f'split_fold{k}.json'; pf = params(PE / f'ungrouped/best_gcca_fold{k}.json', f'tuneB_T2_gcca_f{k}', sf)
        out += [job('ungrouped', f'ungrouped_best_gcca_f{k}_s{s}', s, GC, pf, sf, I / f'norm_other/ungrouped_fold{k}.json') for s in SEEDS]
    sp = I / 'split_other/time/split_time.json'; pf = params(PE / 'time/best_gcca_time.json', 'tuneB_T2_gcca_f0', sp)
    out += [job('time', f'best_gcca_time_s{s}', s, GC, pf, sp, I / 'norm_other/time.json') for s in SEEDS]
    SW, NW = I / 'split_withOMS_cn/cv5_folds_reg', I / 'norm_withOMS_cn_reg'
    for k in FOLDS:
        sf = SW / f'split_fold{k}.json'; pf = params(PE / f'R33_withoms/best_gcca_withoms_fold{k}.json', f'tuneB_T2_gcca_f{k}', sf)
        out += [job('R33_withoms', f'best_gcca_withoms_f{k}_s{s}', s, GC, pf, sf, NW / f'withoms_fold{k}.json', gdir=W / 'graphs_all',
                    labf=LABW, tgt=W / 'target_withOMS.csv', grid=W / 'grids_all',
                    grp=I / 'grouping_cn/groups_withOMS/split_assignment_new.csv') for s in SEEDS]
    for k in FOLDS:
        sf = I / f'split_lnysc/split_fold{k}.json'; pf = params(PE / f'R33_lnysc/best_gcca_lnysc_fold{k}.json', f'tuneB_T2_gcca_f{k}', sf)
        out += [job('R33_lnysc', f'best_gcca_lnysc_f{k}_s{s}', s, GC, pf, sf, I / f'norm_lnysc/lnysc_fold{k}.json') for s in SEEDS]
    for k in FOLDS:   # after T8 fold k is tuned
        sf = CV / f'split_fold{k}.json'; pf = params(PE / f'group/abl_nochg_gcca_fold{k}.json', f'tuneB_T8_nochg_gcca_f{k}', sf)
        if pf:
            out += [job('group', f'abl_nochg_gcca_f{k}_s{s}', s, GC + ' --no_charge', pf, sf, NCV / f'cv5_fold{k}.json') for s in SEEDS]
    return out


def add():
    have = {l.split('\t')[0] for l in open(Q)} if Q.exists() else set()
    new = [(r, d) for r, d in rows() if r[0] not in have]
    for r, d in new:
        assert d is None or not d.exists(), f'{d} exists (never overwritten)'
    for p in (OL, QL):
        p.mkdir(parents=True, exist_ok=True)
    with open(Q, 'a') as f:
        for r, _ in new:
            f.write('\t'.join(map(str, r)) + '\n')
    print(len(new), 'jobs added ->', Q, f'(total {len(have) + len(new)})')


if __name__ == '__main__':
    assert sys.argv[1:] == ['add']
    add()
