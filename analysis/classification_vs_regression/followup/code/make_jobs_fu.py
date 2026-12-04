#!/usr/bin/env python3
"""Instruction 35 follow-up jobs (followup/jobs.tsv, run by followup/code/gpu_runner.py):
 1. fu_tune_C_cgcnn_f2/f4: CGCNN split 3, 5 studies from scratch (cgcnn_tune_cls_fu.py, 100 COMPLETE, 150/20)
 2. r28_<STUDY>: R28 for the 11 flagged studies now, and for the two re-tuned CGCNN studies after their tuning
 3. final re-training (seeds 22/32/42, 300/30) of every model that uses a flagged / re-tuned study; each waits for the
    study's choice file and does nothing (exit 0, NO_RETRAIN) unless R28 was adopted or the study was re-tuned.
Commands are the instr35/jobs.tsv commands with paths moved to followup/ and the follow-up code copies."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import re, subprocess, sys
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup'); H = F.parent
PY = str(_P(_os.environ.get('CMONET_PY_YSH_CHARGE', __import__('sys').executable)))
J = [l.rstrip('\n').split('\t') for l in open(H / 'jobs.tsv') if l.strip() and not l.startswith('#')]
JD = {j[0]: j for j in J}
FLAGGED = [l.split()[0] for l in subprocess.run(
    f'for s in $(ls {H}/tuning/studies | grep -v "\\.log$" | grep -v -e cgcnn_f2 -e cgcnn_f4); do {PY} {F}/code/r28_study.py $s --plan; done',
    shell=True, capture_output=True, text=True).stdout.splitlines() if 'flags: [' in l]
assert len(FLAGGED) == 11, FLAGGED
RET = ['tune_C_cgcnn_f2', 'tune_C_cgcnn_f4']
out = []
for st in RET:
    j = JD[st]; c = j[4].replace(str(H / 'tuning/studies'), str(F / 'tuning/studies'))
    c = c.replace(str(H / 'code/cgcnn_tune_cls.py'), str(F / 'code/cgcnn_tune_cls_fu.py'))
    a, b = c.split(' && ', 2)[:2], c.split(' && ', 2)[2]
    c = ' && '.join(a) + ' && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ' + b
    assert c.count(str(F)) >= 5 and str(H / 'tuning/studies') not in c
    out.append(['fu_' + st, '1', str(F / 'code'), '-', c])
for st in FLAGGED + RET:
    w = '-' if st in FLAGGED else f'{F}/tuning/studies/{st}/best_params.json|fu_{st}'
    out.append([f'r28_{st}', '1', str(F / 'code'), w, f'{PY} {F}/code/r28_study.py {st}'])
for st in FLAGGED + RET:
    choice = F / 'tuning/choice' / f'{st}.json'
    for j in J:
        if not j[3].endswith('|' + st):
            continue
        c = j[4]; first, rest = c.split(' && ', 1)
        m = re.match(rf'{re.escape(PY)} {re.escape(str(H / "code/make_params.py"))} (cmonet|cgcnn) (\S+) (?:(\d) )?(\S+)$', first)
        kind, k, par = m.group(1), m.group(3), m.group(4)
        npar = par.replace(str(H / 'params'), str(F / 'params'))
        mp = f'{PY} {F}/code/make_params_fu.py {kind} {choice} ' + (f'{k} ' if k else '') + npar
        rest = rest.replace(par, npar).replace(str(H / 'runs'), str(F / 'runs')).replace(str(H / 'oom_log'), str(F / 'oom_log'))
        if kind == 'cgcnn':
            rest = rest.replace(f'{H}/code/run_cgcnn_final.py {npar} --', f'{F}/code/run_cgcnn_final_fu.py {npar} {F}/oom_log/{j[0]}.json --')
            rest = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ' + rest
        assert str(H / 'params') not in rest and str(H / 'runs') not in rest and str(H) + '/code/run_cgcnn' not in rest, rest
        cmd = f'{mp}; rc=$?; if [ $rc -eq 10 ]; then echo NO_RETRAIN; exit 0; elif [ $rc -ne 0 ]; then exit $rc; fi; {rest}'
        out.append([j[0], '1', j[2], f'{choice}|r28_{st}', cmd])
(F / 'jobs.tsv').write_text(''.join('\t'.join(o) + '\n' for o in out))
print(len(out), 'jobs'); [print(o[0], o[3][-60:]) for o in out[:15]]
import collections; print(collections.Counter(o[0].rsplit('_f', 1)[0] for o in out[15:]))
