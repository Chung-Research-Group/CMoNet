#!/usr/bin/env python3
"""Instruction 15: gpu_queue3.py + a disk check. Before each job start the free space of the log directory's file
system is read (shutil.disk_usage); below --min_free_gb (default 10) no job is started, a STOP file is written and a
LOWDISK line goes to the manifest. While a STOP file exists no new job is started (running jobs finish; then
RUNNER_END 'STOP file'). Instruction 20: --gpus_file FILE (optional) re-read every loop: the usable GPU list = its
whitespace-separated indices (falls back to --gpus when missing or empty). Everything else as gpu_queue3.py.
gpu_queue3.py docstring: Instruction 8: gpu_queue2.py with an end condition. The runner EXITS by itself when every job of the queue file
is finished (OK, or FAIL after 3 attempts) and nothing is running (writes RUNNER_END to the manifest); wait_file must be
'-' (no job waits for another). A STOP file still ends it early. While jobs are pending but cannot start because
other users hold the GPUs, a BLOCKED line is written every 30 min.
Original docstring: Instruction 5: priority GPU queue (copy of gpu_queue.py; placement only, training code untouched).
Differences to gpu_queue.py:
  * priority = line order in the queue file, re-read every loop (lines can be inserted anywhere; a not yet started
    job whose line was removed is dropped)
  * wait_file: a job is not started before this file exists ('-' = no condition)
  * strict order: if the highest-priority startable job does not fit (e.g. needs 2 free GPUs), no lower-priority job
    is started in that loop (no overtaking)
Queue file, one job per line:
    name <TAB> slots <TAB> ngpu <TAB> cwd <TAB> done_file <TAB> wait_file <TAB> command
A GPU is usable when it holds no compute process that this queue did not start (nvidia-smi) and the jobs this queue
put on it use fewer than 'slots' of its capacity (slots: 1 = whole GPU, 3 = one third, ...; same value for all jobs
sharing a GPU). Jobs needing ngpu > 1 take whole free GPUs. A job is OK when done_file exists and is non-empty;
failed jobs are retried up to 3 times, the retry on a whole GPU. Log: <logdir>/<name>.log, manifest.tsv.
Usage: python gpu_queue.py QUEUE_TSV LOGDIR [--gpus "0 1 ..."]"""
import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


def foreign_busy(own_pids):
    """GPU indices holding a compute process not started by this queue."""
    uuid = {}
    for l in subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
                            capture_output=True, text=True).stdout.splitlines():
        i, u = [x.strip() for x in l.split(',')]
        uuid[u] = int(i)
    busy = set()
    for l in subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'],
                            capture_output=True, text=True).stdout.splitlines():
        if not l.strip():
            continue
        pid, u = [x.strip() for x in l.split(',')]
        if int(pid) not in own_pids:
            busy.add(uuid[u])
    return busy


def descendants(pid):
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        out.add(p)
        try:
            kids = Path(f'/proc/{p}/task/{p}/children').read_text().split()
        except OSError:
            kids = []
        todo += [int(k) for k in kids]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('queue'); ap.add_argument('logdir')
    ap.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    ap.add_argument('--min_free_gb', type=float, default=10.0)
    ap.add_argument('--gpus_file', default=None)
    a = ap.parse_args()
    log = Path(a.logdir); log.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split()]
    man = open(log / 'manifest.tsv', 'a')
    started, running, attempts, failed_final, retry = set(), [], {}, set(), []

    def W(*x):
        man.write('\t'.join([time.strftime('%F %T')] + [str(v) for v in x]) + '\n'); man.flush()

    W('RUNNER_START', os.getpid(), a.queue)
    last_blocked = 0.0
    while True:
        jobs = []                                       # current file order = priority
        for line in open(a.queue):
            if not line.strip() or line.startswith('#'):
                continue
            name, slots, ngpu, cwd, done, wait, cmd = line.rstrip('\n').split('\t', 6)
            jobs.append(dict(name=name, slots=int(slots), ngpu=int(ngpu), cwd=cwd, done=Path(done),
                             wait=None if wait == '-' else Path(wait), cmd=cmd))
            assert wait == '-', f'{name}: wait_file is not allowed in gpu_queue3'
        names = {j['name'] for j in jobs}
        for r in list(running):
            if r['p'].poll() is None:
                continue
            running.remove(r); j = r['job']
            ok = j['done'].is_file() and j['done'].stat().st_size > 0
            W('OK' if ok else 'FAIL', j['name'], 'gpu' + ','.join(map(str, r['gpus'])), f"{time.time() - r['t0']:.0f}",
              f"rc={r['p'].returncode}", f"attempt={attempts[j['name']]}")
            if not ok:
                shutil.copy(log / f"{j['name']}.log", log / f"{j['name']}.attempt{attempts[j['name']]}.log")
                if attempts[j['name']] < 3:
                    retry.append(j['name']); started.discard(j['name'])
                else:
                    failed_final.add(j['name'])
        pending = []
        for j in jobs:
            if j['name'] in started or j['name'] in failed_final:
                continue
            if j['name'] not in attempts and j['done'].is_file() and j['done'].stat().st_size > 0:
                started.add(j['name']); W('SKIP', j['name']); continue
            if j['name'] in retry:
                j['slots'] = 1
            pending.append(j)
        if a.gpus_file and Path(a.gpus_file).is_file():
            gl = [int(g) for g in Path(a.gpus_file).read_text().split()]
            if gl and gl != gpus:
                W('GPUS', ','.join(map(str, gl))); gpus[:] = gl
        own = set()
        for r in running:
            own |= descendants(r['p'].pid)
        busy = foreign_busy(own)
        for j in pending:
            if j['wait'] is not None and not j['wait'].exists():
                continue
            use = {g: [r for r in running if g in r['gpus']] for g in gpus}
            free = [g for g in gpus if g not in busy and not use[g]]
            if j['ngpu'] > 1 or j['slots'] == 1:
                cand = free[:j['ngpu']] if len(free) >= j['ngpu'] else None
            else:
                part = [g for g in gpus if g not in busy and use[g] and all(r['job']['slots'] == j['slots'] and r['job']['ngpu'] == 1
                                                                          for r in use[g]) and len(use[g]) < j['slots']]
                part.sort(key=lambda g: -len(use[g]))
                cand = [part[0]] if part else (free[:1] or None)
            if not cand:
                break                                   # strict priority: nobody overtakes this job
            if (log / 'STOP').exists():
                break                                   # STOP: no new job
            free_gb = shutil.disk_usage(log).free / 2 ** 30
            if free_gb < a.min_free_gb:
                W('LOWDISK', f'{free_gb:.1f} GB free < {a.min_free_gb} GB', 'not starting', j['name'])
                (log / 'STOP').write_text(time.strftime('%F %T') + f' LOWDISK {free_gb:.1f} GB\n')
                break
            started.add(j['name']); attempts[j['name']] = attempts.get(j['name'], 0) + 1
            if j['name'] in retry:
                retry.remove(j['name'])
            logf = open(log / f"{j['name']}.log", 'w')
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=','.join(map(str, cand)))
            p = subprocess.Popen(['bash', '-c', j['cmd']], cwd=j['cwd'], stdout=logf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env)
            running.append(dict(job=j, p=p, gpus=cand, t0=time.time()))
            W('START', j['name'], 'gpu' + ','.join(map(str, cand)), '-', '-', f"attempt={attempts[j['name']]}")
            busy = foreign_busy(own | descendants(p.pid))
        if not running and not pending:
            W('RUNNER_END', 'ok' if not failed_final else f'failed_final={sorted(failed_final)}')
            break
        if pending and not running and time.time() - last_blocked > 1800:
            W('BLOCKED', len(pending), 'pending, no job running; foreign GPUs', sorted(busy)); last_blocked = time.time()
        if (log / 'STOP').exists() and not running:
            W('RUNNER_END', 'STOP file'); break
        time.sleep(20)


if __name__ == '__main__':
    main()
