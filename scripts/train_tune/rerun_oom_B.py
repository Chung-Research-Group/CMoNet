#!/usr/bin/env python3
"""Instruction 24 step 1 for one tuning study (one queue job on one whole GPU):
 (1) supplement 2: every FAIL (OOM) setting of the study is re-run alone on this GPU, through the study's own tuning
     command (same data / epochs / patience / seed; tune_*_fold.py --enqueue_file --stop_after_oom, a fresh sqlite file
     per sub-run under studies/<name>/rerun_oom/). Settings are grouped by the memory-relevant parameters (batch size and
     layer sizes; lr / weight_decay / dropout do not change memory). Each group is probed with its first setting; if that
     probe runs out of memory alone, every setting of the group is recorded as 'OOM alone (same memory key)' without
     running; otherwise the remaining settings of the group are run as well (a later OOM ends that sub-run, the rest is
     continued in the next one). Result: rerun_oom/configs.csv, rerun_oom/result.json (best re-run val AUC).
 (2) R28 boundary check on the best after (1): lr or weight_decay in the outer 5 % of the log10 search range -> a new
     50-trial study (TPE seed 42) with that bound widened by one decade (studies/<name>/r28/); adopted only if higher.
 (3) finalize_B.py study <name> (params_final) and make_jobs_B_final.py add (retraining jobs of this study appended).
Usage: rerun_oom_B.py STUDY_NAME"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, fcntl, json, math, shlex, subprocess, sys, time
from pathlib import Path
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
B = legacy('revision/stageB'); ST = B / 'studies'; PY = _P(_os.environ.get('CMONET_PY_YSH_CHARGE', __import__('sys').executable))
name = sys.argv[1]; D = ST / name; R = D / 'rerun_oom'
for d, fin in ((R, 'result.json'), (D / 'r28', 'best_params.json')):   # a queue retry: keep the earlier attempt aside
    if d.exists() and not (d / fin).exists():
        j = 1
        while d.with_name(f'{d.name}_attempt{j}').exists():
            j += 1
        d.rename(d.with_name(f'{d.name}_attempt{j}'))
R.mkdir(exist_ok=True)
CG = name.startswith('tuneB_C_')
MEM = ('batch_size', 'atom_fea_len', 'n_conv', 'h_fea_len', 'n_h') if CG else \
      ('batch_size', 'embed_dim', 'fusion_hidden_dim', 'atom_fea_len', 'n_conv', 'graph_hidden_dim', 'grid_hidden_dim', 'n_attn_heads')
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
log = open(R / 'rerun.log', 'a')
def say(*a):
    print(time.strftime('%F %T'), *a, file=log, flush=True)

# the study's own tuning command (jobs_tune_B.tsv, 'then' branch = --resume form) without --resume / output / storage
_l = next(l.split('\t') for l in open(B / 'jobs_tune_B.tsv') if l.split('\t')[0] == name); cmd, CWD = _l[6], _l[3]
cmd = cmd.split('; then ', 1)[1].split('; else', 1)[0].split(' >> ')[0]
tok = shlex.split(cmd); env = [t for t in tok if '=' in t and not t.startswith('-')]; tok = [t for t in tok if t not in env]
out = []; i = 0
while i < len(tok):
    if tok[i] == '--resume':
        i += 1; continue
    if tok[i] in ('--output', '--storage', '--n_trials', '--study_name'):
        i += 2; continue
    out.append(tok[i]); i += 1
BASE = out


def sub(tag, extra):
    """one sub-run in a fresh sqlite file; returns its trials"""
    o = R / tag if not tag.startswith('r28') else D / 'r28'
    o.mkdir(exist_ok=True); db = o / 'study.db'
    assert not db.exists(), db
    c = BASE + ['--output', str(o), '--storage', f'sqlite:///{db}'] + ([] if CG else ['--study_name', name]) + extra
    with open(o / 'run.log', 'a') as f:
        rc = subprocess.run(c, env={**__import__('os').environ, **dict(e.split('=', 1) for e in env)}, stdout=f, stderr=subprocess.STDOUT, cwd=CWD).returncode
    st = optuna.load_study(study_name=None, storage=f'sqlite:///{db}')
    return rc, st.trials


# ---------------- (1) supplement-2 re-run
oom = json.loads((D / 'oom_trials.json').read_text()) if (D / 'oom_trials.json').exists() else []
groups = {}
for x in oom:
    groups.setdefault(tuple(x['params'].get(k) for k in MEM), []).append(x)
say(f'{name}: {len(oom)} OOM settings, {len(groups)} memory keys')
rows = []; n = 0
if (R / 'result.json').exists():
    groups = {}
for gi, (key, xs) in enumerate(groups.items()):
    todo = list(xs); first = True
    while todo:
        n += 1; f = R / f'cfg_{n:03d}.json'; f.write_text(json.dumps([x['params'] for x in todo]))
        rc, tr = sub(f'run_{n:03d}', ['--n_trials', str(len(todo)), '--enqueue_file', str(f), '--stop_after_oom'])
        done = [t for t in tr if t.state.name == 'COMPLETE']
        for x, t in zip(todo, tr):
            if t.state.name == 'COMPLETE':
                rows.append(dict(orig_trial=x['trial'], key=gi, result='COMPLETE', val_auc=t.value, params=json.dumps(x['params'])))
        k = len(done)
        if k < len(todo):                                   # todo[k] ran out of memory (or the run crashed) alone
            bad = todo[k]
            if first and k == 0:
                say(f'key {gi} {dict(zip(MEM, key))}: probe OOM alone (rc {rc}) -> {len(todo)} settings OOM by key')
                rows += [dict(orig_trial=x['trial'], key=gi, result='OOM alone' if j == 0 else 'OOM alone (same memory key)',
                              val_auc='', params=json.dumps(x['params'])) for j, x in enumerate(todo)]
                todo = []
            else:
                rows.append(dict(orig_trial=bad['trial'], key=gi, result=f'OOM alone (rc {rc})', val_auc='', params=json.dumps(bad['params'])))
                todo = todo[k + 1:]
        else:
            todo = []
        first = False
    say(f'key {gi} done')
if (R / 'result.json').exists():
    res = json.loads((R / 'result.json').read_text())
else:
    with open(R / 'configs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['orig_trial', 'key', 'result', 'val_auc', 'params']); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r['result'] == 'COMPLETE']
    res = dict(study=name, n_oom_settings=len(oom), n_memory_keys=len(groups), n_complete_alone=len(ok),
               n_oom_alone=len(rows) - len(ok), best_val_auc=None, best_params=None)
    if ok:
        b = max(ok, key=lambda r: r['val_auc'])
        res.update(best_val_auc=b['val_auc'], best_params=json.loads(b['params']), best_orig_trial=b['orig_trial'])
    (R / 'result.json').write_text(json.dumps(res, indent=1))
say('rerun result', json.dumps({k: v for k, v in res.items() if k != 'best_params'}))

# ---------------- (2) R28 boundary check on the best after (1)
stored = json.loads((D / 'best_params.json').read_text())
bp, ba = stored['best_params'], stored['best_val_auc']
if res['best_val_auc'] is not None and res['best_val_auc'] > ba:
    bp, ba = res['best_params'], res['best_val_auc']
extra = []; flags = []
for p, (lo, hi) in RNG.items():
    fr = (math.log10(bp[p]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    if fr <= 0.05 or fr >= 0.95:
        lo2, hi2 = (lo / 10, hi) if fr <= 0.05 else (lo, hi * 10)
        extra += ['--lr_range' if p == 'lr' else '--wd_range', str(lo2), str(hi2)]; flags.append(f'{p}:{"low" if fr <= 0.05 else "high"}')
say('R28 flags on best after re-run:', flags or 'none')
if flags and not (D / 'r28/best_params.json').exists():
    rc, tr = sub('r28', ['--n_trials', '50'] + extra)
    say(f'R28 study rc {rc}, complete {sum(t.state.name == "COMPLETE" for t in tr)}/50')
    if not (D / 'r28/best_params.json').exists() and any(t.state.name == 'COMPLETE' for t in tr):
        bt = max((t for t in tr if t.state.name == 'COMPLETE'), key=lambda t: t.value)
        (D / 'r28/best_params.json').write_text(json.dumps(dict(best_val_auc=bt.value, best_params=bt.params, note='from study.db')))
(D / 'r28_flags.json').write_text(json.dumps(dict(flags=flags, args=extra)))

# ---------------- (3) final params and retraining jobs
subprocess.run([str(PY), str(B / 'code/finalize_B.py'), 'study', name], check=True, stdout=log, stderr=subprocess.STDOUT)
with open(B / 'jobs_B_final.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    subprocess.run([str(PY), str(B / 'code/make_jobs_B_final.py'), 'add'], check=True, stdout=log, stderr=subprocess.STDOUT)
(R / 'DONE').write_text(time.strftime('%F %T'))
say('done')
