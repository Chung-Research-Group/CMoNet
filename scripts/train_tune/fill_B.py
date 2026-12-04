#!/usr/bin/env python3
"""Instruction 25 step 1 for one tuning study (one queue job on one whole GPU):
 (1) fill: the stored study (studies/<name>/study.db) is continued with its own tuning command (--resume) until it holds
     100 COMPLETE trials (--n_complete 100). Search space unchanged (batch 256 included). A trial that runs out of memory is
     run again in the same process with the same setting as batch/2 x 2 gradient accumulation (--accum_on_oom; effective
     batch unchanged; trial user_attr grad_accum = 2). If that also fails it stays FAIL and is counted.
 (2) R28 on the filled best (rule fixed in advance): lr or weight_decay in the outer 5 % of the log10 range -> that bound
     widened by one decade, new study studies/<name>/r28_fill/ filled to 50 COMPLETE trials (TPE seed 42, same accumulation
     fallback); adopted only if its best val AUC is higher.
 (3) stageB/params_final2/<name>.json (final params, source, grad_accum of the chosen trial) and fill_summary.json.
The instruction-24 supplement-2 re-runs and r28/ studies are superseded (kept on disk, not used).
Usage: fill_B.py STUDY_NAME"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, math, os, shlex, subprocess, sys, time
from pathlib import Path
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
B = legacy('revision/stageB'); ST = B / 'studies'; PF2 = B / 'params_final2'; PF2.mkdir(exist_ok=True)
name = sys.argv[1]; D = ST / name; CG = name.startswith('tuneB_C_')
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
log = open(D / 'fill.log', 'a')
def say(*a):
    print(time.strftime('%F %T'), *a, file=log, flush=True)

_l = next(l.split('\t') for l in open(B / 'jobs_tune_B.tsv') if l.split('\t')[0] == name); cmd, CWD = _l[6], _l[3]
cmd = cmd.split('; then ', 1)[1].split('; else', 1)[0].split(' >> ')[0]
tok = shlex.split(cmd); env = dict(t.split('=', 1) for t in tok if '=' in t and not t.startswith('-'))
tok = [t for t in tok if not ('=' in t and not t.startswith('-'))]
base = []; i = 0
while i < len(tok):
    if tok[i] == '--resume':
        i += 1; continue
    if tok[i] in ('--output', '--storage', '--n_trials') + (() if CG else ('--study_name',)):
        i += 2; continue
    base.append(tok[i]); i += 1


def run(out, storage, extra, logf):
    c = base + ['--output', str(out), '--storage', storage, '--resume', '--accum_on_oom'] + extra
    if not CG:
        c += ['--study_name', name]
    with open(logf, 'a') as f:
        return subprocess.run(c, env={**os.environ, **env}, cwd=CWD, stdout=f, stderr=subprocess.STDOUT).returncode


def counts(storage):
    s = optuna.load_study(study_name=None, storage=storage); tr = s.trials
    c = [t for t in tr if t.state.name == 'COMPLETE']
    b = max(c, key=lambda t: t.value) if c else None
    return s, dict(n_trials=len(tr), complete=len(c), fail=sum(t.state.name == 'FAIL' for t in tr),
                   accum_complete=sum(t.user_attrs.get('grad_accum', 1) > 1 for t in c),
                   best_val_auc=b.value if b else None, best_trial=b.number if b else None,
                   best_params=b.params if b else None, best_grad_accum=b.user_attrs.get('grad_accum', 1) if b else None)


S0 = f'sqlite:///{D}/study.db'
_, before = counts(S0)
say(f'{name}: before {before["complete"]} COMPLETE / {before["fail"]} FAIL, best {before["best_val_auc"]}')
if before['complete'] < 100:
    rc = run(D, S0, ['--n_trials', '100', '--n_complete', '100'], D / 'fill_run.log'); say('fill rc', rc)
_, after = counts(S0)
say(f'after {after["complete"]} COMPLETE / {after["fail"]} FAIL ({after["accum_complete"]} with accumulation), best {after["best_val_auc"]}')
if after['complete'] < 100:
    say('STOP: fewer than 100 COMPLETE after the bounded fill'); (D / 'FILL_INCOMPLETE').write_text(json.dumps(after)); sys.exit(3)

bp, ba, src, acc = after['best_params'], after['best_val_auc'], f'{D}/study.db trial {after["best_trial"]}', after['best_grad_accum']
extra, flags = [], []
for p, (lo, hi) in RNG.items():
    fr = (math.log10(bp[p]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    if fr <= 0.05 or fr >= 0.95:
        lo2, hi2 = (lo / 10, hi) if fr <= 0.05 else (lo, hi * 10)
        extra += ['--lr_range' if p == 'lr' else '--wd_range', str(lo2), str(hi2)]; flags.append(f'{p}:{"low" if fr <= 0.05 else "high"}')
say('R28 flags on the filled best:', flags or 'none')
r28 = None
if flags:
    R = D / 'r28_fill'; R.mkdir(exist_ok=True); S1 = f'sqlite:///{R}/study.db'
    rc = run(R, S1, ['--n_trials', '50', '--n_complete', '50'] + extra, R / 'run.log'); _, r28 = counts(S1)
    r28.update(rc=rc, ranges=extra)
    say(f'R28 rc {rc}: {r28["complete"]} COMPLETE / {r28["fail"]} FAIL, best {r28["best_val_auc"]}')
    if r28['best_val_auc'] is not None and r28['best_val_auc'] > ba:
        bp, ba, src, acc = r28['best_params'], r28['best_val_auc'], f'{R}/study.db trial {r28["best_trial"]}', r28['best_grad_accum']
fixed = {} if CG else {'charge_embed_dim': 16}
dec = 'R28 widened range (higher)' if r28 and src.startswith(str(D / 'r28_fill')) else 'filled study best'
(PF2 / f'{name}.json').write_text(json.dumps(dict(best_params={**bp, **fixed}, best_val_auc=ba, source=src, decision=dec,
                                                  grad_accum=acc), indent=2))
(D / 'fill_summary.json').write_text(json.dumps(dict(study=name, before=before, after=after, r28_flags=flags, r28=r28,
                                                      final=dict(best_val_auc=ba, source=src, decision=dec, grad_accum=acc)), indent=1))
(D / 'FILL_DONE').write_text(time.strftime('%F %T')); say('done', dec, ba)
