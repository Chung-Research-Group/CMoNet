#!/usr/bin/env python3
"""R33 2-2b (Ln/Y/Sc excluded from training) for stage B: job builder, stage B equivalent of the R33_lnysc block of
revision/code/make_jobs_v3_final.py. Feeds analysis 2-2b of revision/results_revision_v3/R33_oms/r33_analyze.py
((b) Ln/Y/Sc removed from train, val and test, compared with (a) the stage B group cv5 runs best_none / abl_graphonly
evaluated with Ln/Y/Sc removed from the test set only; Nadeau-Bengio test on split-wise seed means).

Models (as v3): best_none = CMoNet (Mean), '--fusion_type none', params params_final2/tuneB_T1_none_f{k}.json;
               abl_graphonly = Graph only, '--fusion_type gate --no_grid --no_volume', params params_final2/tuneB_T4_nogrid_f{k}.json.
Data: v3 noOMS 2,674 (stageB/data labels/target/graphs_v3_all, stageB_input/grids_v3_all fixed05, groups_2676);
folds stageB_input/split_lnysc/split_fold{k}.json (make_split_lnysc_B.py), norm stageB_input/norm_lnysc/lnysc_fold{k}.json.
Params file per (model, fold): stageB/lnysc/params/{name}_lnysc_fold{k}.json = best_params of params_final2 as they are
+ fixed_params n_strong/n_weak recomputed on the Ln/Y/Sc-free train set (as make_jobs_B_final2.params / instr8_prep.params).
A fold is skipped while its params_final2 file does not exist yet (re-run later: only new jobs are appended).
Command: same as make_jobs_B_final2.job(): train_reg_B.py wrapped in oom_accum_retry.py (OOM log stageB/lnysc/oom_log),
then disk_log.py with STOP dir stageB/queue_logs_fill. Run dirs stageB/runs/R33_lnysc/{name}_lnysc_f{k}_s{seed}, seeds
22/32/42; a job is not written when its run dir exists (never overwritten). Queue: stageB/lnysc/jobs.tsv (appended).
Usage: make_jobs_B_lnysc.py add"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
PY = ROOT / 'envs/ysh_charge/bin/python'; ENV = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'
TR = B / 'code/train_reg_B.py'
PF, RV, LN = B / 'params_final2', B / 'runs', B / 'lnysc'
PE, OL, Q = LN / 'params', LN / 'oom_log', LN / 'jobs.tsv'
LAB, TGT, GD, GRID = B / 'data/labels_v3.csv', B / 'data/target_v3.csv', B / 'data/graphs_v3_all', I / 'grids_v3_all'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
SL, NL = I / 'split_lnysc', I / 'norm_lnysc'
SEEDS, FOLDS = (22, 32, 42), range(5)
MODELS = {'best_none': ('--fusion_type none', 'T1_none'),
          'abl_graphonly': ('--fusion_type gate --no_grid --no_volume', 'T4_nogrid')}
EXP = 'R33_lnysc'
lab = {l.split(',')[0]: int(l.split(',')[1]) for l in open(LAB).read().split('\n')[1:] if l}


def params(out, g, k, sf):
    src = PF / f'tuneB_{g}_f{k}.json'
    if not src.exists():
        return None
    fp = json.loads(src.read_text()); tr = json.loads(Path(sf).read_text())['train']; s = sum(lab[m] for m in tr)
    d = {'fixed_params': {'n_strong': s, 'n_weak': len(tr) - s}, 'best_params': fp['best_params'], 'source': str(src),
         'split_file': str(sf)}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        assert json.loads(out.read_text()) == d, f'{out} differs from {src} (params_final2 changed?)'
    else:
        out.write_text(json.dumps(d, indent=2))
    return out


def job(name, exp, run, s, flags, pf, sf, ns, gdir=GD, labf=LAB, tgt=TGT, grid=GRID, grp=GRP):
    rd = RV / exp
    cmd = (f'{ENV} {PY} {TR} --run_name {run} --seed {s} {flags} --params_json {pf} --label_file {labf} --target_file {tgt} '
           f'--graph_dir {gdir} --grid_dir {grid} --grid_format fixed05 --norm_stats_file {ns} --split_file {sf} '
           f'--group_file {grp} --result_dir {rd}')
    cmd = (f'{PY} {B}/code/oom_accum_retry.py {pf} {rd / run} {OL}/{run}.json -- {cmd} && '
           f'{PY} -I {B}/code/disk_log.py {B} {B}/queue_logs_fill {run}')
    return (name, 1, 1, REV / 'code', rd / run / 'test_predictions.csv', '-', cmd), rd / run


def add():
    have = {l.split('\t')[0] for l in open(Q)} if Q.exists() else set()
    rows, skipped = [], []
    for k in FOLDS:
        sf, ns = SL / f'split_fold{k}.json', NL / f'lnysc_fold{k}.json'
        assert sf.exists() and ns.exists(), (sf, ns)
        for name, (fl, g) in MODELS.items():
            pf = params(PE / f'{name}_lnysc_fold{k}.json', g, k, sf)
            if not pf:
                skipped.append(f'{name} f{k} (no params_final2/tuneB_{g}_f{k}.json)'); continue
            for s in SEEDS:
                run = f'{name}_lnysc_f{k}_s{s}'
                rows.append(job(f'B_r33_{run}', EXP, run, s, fl, pf, sf, ns))
    new = [(r, d) for r, d in rows if r[0] not in have and not d.exists()]
    exist = [d for r, d in rows if r[0] not in have and d.exists()]
    LN.mkdir(parents=True, exist_ok=True); OL.mkdir(parents=True, exist_ok=True)
    with open(Q, 'a') as f:
        for r, _ in new:
            f.write('\t'.join(map(str, r)) + '\n')
    print(len(new), 'jobs added ->', Q, f'(total {len(have) + len(new)})')
    for d in exist:
        print('run dir exists, not queued (never overwritten):', d)
    for x in skipped:
        print('skipped:', x)


if __name__ == '__main__':
    assert sys.argv[1:] == ['add']
    add()
