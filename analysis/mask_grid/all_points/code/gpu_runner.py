#!/usr/bin/env python3
"""[Instruction 36 R72b: copy of instr36/code/gpu_runner.py, H = instr36/r72b, follow-up path and pause marker adjusted.]"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""[Instruction 36 copy of instr35/code/gpu_runner.py: + (d) GPUs running instr35/followup jobs are also busy (from its
logs vs manifest), (e) poll every 5 s so free GPUs go to instruction 36 first, (f) instr35/followup/STOP (pause of the
follow-up runner, created by hand) is removed once no instruction-36 job is pending.]
Instruction 35: copy of instr33/code/gpu_runner.py + (a) ngpu per job (PMT 2 GPUs), (b) wait_file per job ('-' = none),
(c) jobs.tsv re-read every loop. A GPU is used only when nvidia-smi shows no compute process on it (other users' jobs are
never shared) and this runner has nothing on it. A failed job is retried once. STOP file -> no new job.
jobs.tsv: name <TAB> ngpu <TAB> cwd <TAB> wait <TAB> command; wait = '-' or 'FILE|JOB': start when FILE exists;
if JOB has failed for good (both attempts), the job is not run and gets rc SKIP in the manifest.  Logs: logs/<name>.log; manifest: runner_manifest.tsv
(name, gpus, start, end, rc, attempt). Writes RUNNER_END."""
import subprocess, time, os
from pathlib import Path
H = legacy('revision/stageB_final_gcca/instr36/r72b'); (H / 'logs').mkdir(exist_ok=True)
GPUS = list(range(8)); MAXT = 120 * 3600
FU = H.parents[1] / 'instr35/followup'


def followup_gpus():
    """GPUs of follow-up jobs started (log header) but not yet in its manifest."""
    import re
    ended = {}
    if (FU / 'runner_manifest.tsv').exists():
        for l in open(FU / 'runner_manifest.tsv'):
            x = l.rstrip('\n').split('\t'); ended[(x[0], x[5])] = 1
    gs = set()
    for f in (FU / 'logs').glob('*.log'):
        heads = [l for l in open(f, errors='ignore') if l.startswith('== attempt ')]
        if heads:
            m = re.match(r'== attempt (\d+) gpus \[([\d, ]*)\]', heads[-1])
            if m and (f.stem, m.group(1)) not in ended:
                gs |= {int(g) for g in m.group(2).split(',') if g.strip()}
    return gs


def busy_gpus():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.split()
    u = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()
    m = {x.split(', ')[1]: int(x.split(', ')[0]) for x in u}; return {m[i] for i in q if i in m}


def read_jobs():
    return [l.rstrip('\n').split('\t') for l in open(H / 'jobs.tsv') if l.strip() and not l.startswith('#')]


man = open(H / 'runner_manifest.tsv', 'a'); seen = set(); pend = []; run = {}; t0 = time.time(); done = {}; final_fail = set()
while time.time() - t0 < MAXT:
    for j in read_jobs():
        if j[0] not in seen:
            seen.add(j[0]); pend.append((j, 1))
    for key, (p, j, a, ts, f, gs) in list(run.items()):
        if p.poll() is not None:
            f.close(); man.write(f'{j[0]}\t{",".join(map(str, gs))}\t{time.strftime("%F %T", time.localtime(ts))}\t{time.strftime("%F %T")}\t{p.returncode}\t{a}\n'); man.flush()
            del run[key]; done[j[0]] = p.returncode
            if p.returncode != 0 and a == 1:
                pend.append((j, 2))
            elif p.returncode != 0:
                final_fail.add(j[0])
    if not pend and not run:
        break
    if pend and not (H / 'STOP').exists():
        busy = busy_gpus() | followup_gpus(); used = {g for v in run.values() for g in v[5]}
        free = [g for g in GPUS if g not in busy and g not in used]
        for idx, (j, a) in enumerate(list(pend)):
            n = int(j[1])
            if j[3] != '-':
                wf, dep = (j[3].split('|') + [''])[:2]
                if dep in final_fail:
                    pend.remove((j, a)); final_fail.add(j[0]); done[j[0]] = 'SKIP'
                    man.write(f'{j[0]}\t-\t-\t{time.strftime("%F %T")}\tSKIP\t{a}\n'); man.flush(); continue
                if not Path(wf).exists():
                    continue
            if len(free) < n:
                continue
            gs = free[:n]; free = free[n:]; pend.remove((j, a))
            f = open(H / f'logs/{j[0]}.log', 'a'); f.write(f'== attempt {a} gpus {gs} {time.strftime("%F %T")}\n'); f.flush()
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(map(str, gs))}
            p = subprocess.Popen(j[4], shell=True, cwd=j[2], env=env, stdout=f, stderr=subprocess.STDOUT)
            run[j[0]] = (p, j, a, time.time(), f, gs); time.sleep(2)
    if (H / 'STOP').exists() and not run:
        break
    if not pend and (FU / 'STOP').exists() and (H / 'FOLLOWUP_PAUSED_BY_R72B').exists():
        (FU / 'STOP').unlink(); (H / 'FOLLOWUP_PAUSED_BY_R72B').rename(H / 'FOLLOWUP_RESUMED'); (H / 'FOLLOWUP_RESUMED').write_text(time.strftime('%F %T'))
    time.sleep(5)
(H / 'RUNNER_END').write_text(time.strftime('%F %T') + f' pending {len(pend)} running {len(run)} '
                              f'failed {sorted(k for k, v in done.items() if v != 0 and k in final_fail)}\n')
