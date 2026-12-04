#!/usr/bin/env python3
"""Instruction 33: minimal GPU queue for r64/jobs.tsv (name, cwd, command). One job per GPU; a GPU is used only when
nvidia-smi shows no compute process on it (other users' jobs are never shared). A failed job is retried once.
Logs: r64/logs/<name>.log, manifest r64/manifest.tsv (name, gpu, start, end, rc, attempt). Writes r64/RUNNER_END."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import subprocess, sys, time, os
from pathlib import Path
H = legacy('revision/stageB_final_gcca/instr33') / 'r64'; (H / 'logs').mkdir(exist_ok=True)
jobs = [l.rstrip('\n').split('\t') for l in open(H / 'jobs.tsv') if l.strip()]
GPUS = list(range(8)); MAXT = 48 * 3600


def busy_gpus():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.split()
    u = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()
    m = {x.split(', ')[1]: int(x.split(', ')[0]) for x in u}; return {m[i] for i in q if i in m}


man = open(H / 'manifest.tsv', 'a'); pend = [(j, 1) for j in jobs]; run = {}; t0 = time.time()
while (pend or run) and time.time() - t0 < MAXT:
    for g, (p, j, a, ts, f) in list(run.items()):
        if p.poll() is not None:
            f.close(); man.write(f'{j[0]}\t{g}\t{time.strftime("%F %T", time.localtime(ts))}\t{time.strftime("%F %T")}\t{p.returncode}\t{a}\n'); man.flush()
            del run[g]
            if p.returncode != 0 and a == 1:
                pend.append((j, 2))
    if pend:
        busy = busy_gpus()
        for g in GPUS:
            if g in run or g in busy or not pend:
                continue
            j, a = pend.pop(0); f = open(H / f'logs/{j[0]}.log', 'a'); f.write(f'== attempt {a} gpu {g} {time.strftime("%F %T")}\n'); f.flush()
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}
            p = subprocess.Popen(j[2], shell=True, cwd=j[1], env=env, stdout=f, stderr=subprocess.STDOUT)
            run[g] = (p, j, a, time.time(), f); time.sleep(20)
    time.sleep(30)
(H / 'RUNNER_END').write_text(time.strftime('%F %T') + f' pending {len(pend)} running {len(run)}\n')
