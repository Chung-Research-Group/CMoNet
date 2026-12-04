#!/usr/bin/env python3
"""Instruction 33 R64: job list r64/jobs.tsv (name, cwd, command), built from the R49 time-split commands
(stageB/jobs_B_final.tsv B_time_abl_graphonly*, gcca_main/jobs.tsv G_time_best_gcca*, bench_other_jobs/jobs.tsv Bo_time_*)
with only split file, norm stats, params copy (fixed_params n_strong/n_weak = new train counts), run name, result /
oom-log / PMT folders changed. Hyperparameters are the R49 ones. PMT jobs are last in the list."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, re
from pathlib import Path
R = legacy('revision'); B = R / 'stageB'; H = legacy('revision/stageB_final_gcca/instr33') / 'r64'
L = dict(l.rstrip('\n').split(',')[:2] for l in open(B / 'data/labels_v3.csv') if not l.startswith('mof_id'))
src = {}
for f, n in ((B / 'jobs_B_final.tsv', 'B_time_abl_graphonly_s22'), (B / 'jobs_B_final.tsv', 'B_time_abl_graphonly_nochg_s22'),
             (B / 'gcca_main/jobs.tsv', 'G_time_best_gcca_time_s22'), (B / 'bench_other_jobs/jobs.tsv', 'Bo_time_cgcnn_time_s22'),
             (B / 'bench_other_jobs/jobs.tsv', 'Bo_time_pmt_time_s22')):
    x = next(l.rstrip('\n').split('\t') for l in open(f) if l.split('\t')[0] == n); src[n] = (x[3], x[6])
TIME_SPLIT = str(R / 'stageB_input/split_other/time/split_time.json'); TIME_NORM = str(R / 'stageB_input/norm_other/time.json')
PAR = {'graphonly': B / 'params_exp/time/abl_graphonly_time.json', 'graphonly_nochg': B / 'params_exp/time/abl_graphonly_nochg_time.json',
       'gcca': B / 'gcca_main/params_exp/time/best_gcca_time.json'}
KEY = {'graphonly': 'B_time_abl_graphonly_s22', 'graphonly_nochg': 'B_time_abl_graphonly_nochg_s22', 'gcca': 'G_time_best_gcca_time_s22'}
OLDRUN = {'graphonly': 'abl_graphonly_time_s22', 'graphonly_nochg': 'abl_graphonly_nochg_time_s22', 'gcca': 'best_gcca_time_s22'}


def params(model, tag, split):
    sp = json.loads(Path(split).read_text()); p = json.loads(PAR[model].read_text())
    p['fixed_params'] = dict(n_strong=sum(L[i] == '1' for i in sp['train']), n_weak=sum(L[i] == '0' for i in sp['train']))
    p['source_r49'] = str(PAR[model]); p['split_file'] = split
    f = H / f'params/{model}_{tag}.json'; f.write_text(json.dumps(p, indent=2)); return str(f)


def net_job(model, tag, split, norm, seed, exp):
    cwd, c = src[KEY[model]]; run = f'r64{tag}_{model}_s{seed}'; rd = H / f'runs/{exp}/{model}'
    c = c.split(' && ')[0]   # drop the disk_log step
    c = c.replace(str(PAR[model]), params(model, tag, split)).replace(TIME_SPLIT, split).replace(TIME_NORM, norm)
    c = c.replace(f'{B}/runs/time/{OLDRUN[model]}', str(rd / run)).replace(f'--result_dir {B}/runs/time', f'--result_dir {rd}')
    c = re.sub(r'\S+/oom_log/\S+\.json', str(H / f'oom_log/{run}.json'), c)
    c = c.replace(OLDRUN[model], run).replace('--seed 22', f'--seed {seed}')
    assert str(B / 'runs') not in c and 'params_exp' not in c and TIME_SPLIT not in c, c
    return run, cwd, c


jobs = []
OLD = str(H / 'splits/split_old.json'); NORM_OLD = str(H / 'norm/old.json')
for s in (22, 32, 42):
    for m in ('gcca', 'graphonly', 'graphonly_nochg'):
        jobs.append(net_job(m, 'old', OLD, NORM_OLD, s, 'old'))
    cwd, c = src['Bo_time_cgcnn_time_s22']; run = f'r64old_cgcnn_s{s}'
    c = c.split(' && ')[0].replace(TIME_SPLIT, OLD).replace(f'{B}/runs/time_bench/cgcnn', str(H / 'runs/old/cgcnn'))
    c = c.replace('cgcnn_time_s22', run).replace('--seed 22', f'--seed {s}'); jobs.append((run, cwd, c))
for k in range(5):
    for s in (22, 32, 42):
        jobs.append(net_job('graphonly', f'new{k}', str(H / f'splits/split_new_fold{k}.json'), NORM_OLD, s, 'new'))
for s in (22, 32, 42):
    cwd, c = src['Bo_time_pmt_time_s22']; run = f'r64old_pmt_s{s}'
    parts = [p for p in c.split(' && ') if 'disk_log.py' not in p]
    c = ' && '.join(parts)
    c = (c.replace(f'{B}/bench_other_jobs/pmt_checkpoints/time', str(H / 'pmt_ckpt')).replace(f'{B}/runs/time_bench/pmt', str(H / 'runs/old/pmt'))
          .replace(f'{B}/data/bench_other/pmt/time', str(H / 'pmt/old')).replace(f'{B}/data/bench_other/pmt_src/time', str(H / 'pmt_src/old'))
          .replace('pmt_time_s22', run).replace('--seed 22', f'--seed {s}'))
    assert str(B / 'runs') not in c and 'bench_other' not in c, c
    jobs.append((run, cwd, c))
(H / 'oom_log').mkdir(exist_ok=True)
with open(H / 'jobs.tsv', 'w') as f:
    for j in jobs:
        f.write('\t'.join(j) + '\n')
print(len(jobs), 'jobs'); print(jobs[0][2][:400]); print(jobs[-1][2][:600])
