#!/usr/bin/env python3
"""Instruction 20 supplement 3: OOM rate rule for the groups run two per GPU (T4 w/o grid, T5 w/o graph, T6 w/o charge,
T7 Graph only w/o charge, C CGCNN). Every 10 min, for each study of these groups running with slots 2: OOM rate =
OOM trials / (completed + OOM trials) once >= 20 trials; >= 5 % -> RESUME marker in the study folder, the study's python
process is stopped (the queue retry resumes it on a whole GPU), and the pending studies of the same group are switched to
slots 1 in jobs_tune_B.tsv (atomic rewrite). Log: oom_monitor.log. Ends at TUNE_END / TUNE_STOP_* (or after 72 h)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, re, signal, time
from pathlib import Path
B = legacy('revision/stageB'); ST = B / 'studies'; Q = B / 'queue_logs_tune'; J = B / 'jobs_tune_B.tsv'
GROUPS = ('T4_nogrid', 'T5_nograph', 'T6_nochg_mean', 'T7_graphonly_nochg', 'C_cgcnn'); done_groups = set()


def log(*x):
    with open(B / 'oom_monitor.log', 'a') as f:
        f.write(time.strftime('%F %T ') + ' '.join(map(str, x)) + '\n')


def running():
    st = {}
    for l in (Q / 'manifest.tsv').read_text().splitlines():
        f = l.split('\t')
        if len(f) > 2 and f[1] in ('START', 'OK', 'FAIL'):
            st[f[2]] = f[1]
    return [n for n, s in st.items() if s == 'START']


def slots_of(name):
    for l in J.read_text().splitlines():
        f = l.split('\t')
        if f[0] == name:
            return int(f[1])


def counts(name):
    d = ST / name; o = len(json.loads((d / 'oom_trials.json').read_text())) if (d / 'oom_trials.json').exists() else 0
    lg = ST / f'{name}.log'; c = len(re.findall(r'Trial \d+ done|Trial \d+\s+val_auc=', lg.read_text(errors='ignore'))) if lg.exists() else 0
    return c, o


def py_pids(name):
    out = []
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                if (p / 'comm').read_text().strip() == 'python' and name in (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='ignore'):
                    out.append(int(p.name))
            except OSError:
                pass
    return out


def switch_group(g):
    L = J.read_text().splitlines(); started = set(running()) | {l.split('\t')[2] for l in (Q / 'manifest.tsv').read_text().splitlines() if '\tSTART\t' in l}
    new = []
    for l in L:
        f = l.split('\t')
        if f[0].startswith(f'tuneB_{g}_') and f[0] not in started:
            f[1] = '1'
        new.append('\t'.join(f))
    tmp = J.with_suffix('.tsv.tmp'); tmp.write_text('\n'.join(new) + '\n'); os.replace(tmp, J); log('group', g, 'pending studies -> slots 1')


t0 = time.time(); log('monitor start')
while time.time() - t0 < 72 * 3600 and not (B / 'TUNE_END').exists() and not list(B.glob('TUNE_STOP_*')):
    for n in running():
        g = next((g for g in GROUPS if n.startswith(f'tuneB_{g}_')), None)
        if g is None or slots_of(n) != 2 or (ST / n / 'RESUME').exists() or (ST / n / 'OOM10').exists():
            continue
        c, o = counts(n)
        if c + o >= 20 and o / (c + o) >= 0.05:
            (ST / n / 'RESUME').write_text(f'supplement 3: OOM {o}/{c + o} >= 5 %\n')
            for p in py_pids(n):
                os.kill(p, signal.SIGTERM)
            log(n, f'OOM {o}/{c + o} >= 5 % -> RESUME, stopped, retry alone'); 
            if g not in done_groups:
                switch_group(g); done_groups.add(g)
        elif c + o >= 20 and n not in getattr(counts, 'seen', set()):
            counts.seen = getattr(counts, 'seen', set()) | {n}; log(n, f'OOM {o}/{c + o} < 5 % at check, kept at 2 per GPU')
    time.sleep(600)
log('monitor end')
