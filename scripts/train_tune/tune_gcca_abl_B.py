#!/usr/bin/env python3
"""Instruction 28 step 1: tuning of a new fusion ablation (GCCA version), one queue job on one whole GPU.
Same procedure as the filled stage B studies (fill_B.py): tune_reg_fold.py, same search space, TPE seed 42, max_epochs 100 /
patience 10, until 100 COMPLETE trials (--n_complete 100, bounded 3*100+20), OOM -> 128x2 -> 64x4 -> 32x8 accumulation
(--accum_on_oom), then the R28 boundary rule (lr / weight_decay in the outer 5 % of the log10 range -> that bound widened by
one decade, r28_fill/ study to 50 COMPLETE, adopted only if higher). New study folder studies/<name>/ (never overwritten:
a queue retry resumes the stored study). Final params -> gcca_main/params_final/<name>.json; then
make_jobs_gcca_main.py add (the 15 training jobs of this model are appended to the queue).
Usage: tune_gcca_abl_B.py GROUP FOLD      GROUP = T8_nochg_gcca"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, math, os, subprocess, sys, time, fcntl
from pathlib import Path
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
PY = _P(_os.environ.get('CMONET_PY_YSH_CHARGE', __import__('sys').executable)); G = B / 'gcca_main'; PF = G / 'params_final'
FLAGS = {'T8_nochg_gcca': '--fusion_type gcca --no_charge'}
g, k = sys.argv[1], int(sys.argv[2]); name = f'tuneB_{g}_f{k}'; D = B / 'studies' / name; D.mkdir(exist_ok=True)
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
log = open(D / 'fill.log', 'a')
def say(*a):
    print(time.strftime('%F %T'), *a, file=log, flush=True)
sp = I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json'
base = ([str(PY), str(B / 'code/tune_reg_fold.py')] + FLAGS[g].split() +
        ['--seed', '42', '--max_epochs', '100', '--patience', '10', '--split_file', str(sp),
         '--group_file', str(I / 'grouping_cn/groups_2676/split_assignment_new.csv'), '--label_file', str(B / 'data/labels_v3.csv'),
         '--target_file', str(B / 'data/target_v3.csv'), '--graph_dir', str(B / 'data/graphs_v3_all'), '--grid_dir', str(I / 'grids_v3_all'),
         '--grid_format', 'fixed05', '--norm_stats_file', str(I / f'norm_v2keep_cn/cv5_fold{k}.json'), '--study_name', name])
env = {**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}


def run(out, storage, extra, logf):
    c = base + ['--output', str(out), '--storage', storage, '--resume', '--accum_on_oom'] + extra
    with open(logf, 'a') as f:
        return subprocess.run(c, env=env, cwd=str(B / 'code'), stdout=f, stderr=subprocess.STDOUT).returncode


def counts(storage):
    s = optuna.load_study(study_name=None, storage=storage); tr = s.trials
    c = [t for t in tr if t.state.name == 'COMPLETE']; b = max(c, key=lambda t: t.value) if c else None
    mb = {}
    for t in c:
        m = t.user_attrs.get('micro_batch'); mb[str(m) if m else 'none'] = mb.get(str(m) if m else 'none', 0) + 1
    return dict(n_trials=len(tr), complete=len(c), fail=sum(t.state.name == 'FAIL' for t in tr),
                accum_complete=sum(t.user_attrs.get('grad_accum', 1) > 1 for t in c), micro_batch_counts=mb,
                best_val_auc=b.value if b else None, best_trial=b.number if b else None,
                best_params=b.params if b else None, best_grad_accum=b.user_attrs.get('grad_accum', 1) if b else None)


S0 = f'sqlite:///{D}/study.db'
rc = run(D, S0, ['--n_trials', '100', '--n_complete', '100'], D / 'fill_run.log'); say('tune rc', rc)
after = counts(S0); say(json.dumps({x: v for x, v in after.items() if x != 'best_params'}))
if after['complete'] < 100:
    (D / 'FILL_INCOMPLETE').write_text(json.dumps(after)); say('STOP: fewer than 100 COMPLETE'); sys.exit(3)
bp, ba, src, acc = after['best_params'], after['best_val_auc'], f'{D}/study.db trial {after["best_trial"]}', after['best_grad_accum']
extra, flags = [], []
for p, (lo, hi) in RNG.items():
    fr = (math.log10(bp[p]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    if fr <= 0.05 or fr >= 0.95:
        lo2, hi2 = (lo / 10, hi) if fr <= 0.05 else (lo, hi * 10)
        extra += ['--lr_range' if p == 'lr' else '--wd_range', str(lo2), str(hi2)]; flags.append(f'{p}:{"low" if fr <= 0.05 else "high"}')
say('R28 flags:', flags or 'none'); r28 = None
if flags:
    R = D / 'r28_fill'; R.mkdir(exist_ok=True); S1 = f'sqlite:///{R}/study.db'
    rc = run(R, S1, ['--n_trials', '50', '--n_complete', '50'] + extra, R / 'run.log'); r28 = counts(S1); r28.update(rc=rc, ranges=extra)
    say(f'R28 rc {rc}: {r28["complete"]} COMPLETE, best {r28["best_val_auc"]}')
    if r28['best_val_auc'] is not None and r28['best_val_auc'] > ba:
        bp, ba, src, acc = r28['best_params'], r28['best_val_auc'], f'{R}/study.db trial {r28["best_trial"]}', r28['best_grad_accum']
dec = 'R28 widened range (higher)' if r28 and src.startswith(str(D / 'r28_fill')) else 'study best'
out = PF / f'{name}.json'; assert not out.exists(), out
out.write_text(json.dumps(dict(best_params={**bp, 'charge_embed_dim': 16}, best_val_auc=ba, source=src, decision=dec, grad_accum=acc), indent=2))
(D / 'fill_summary.json').write_text(json.dumps(dict(study=name, after=after, r28_flags=flags, r28=r28,
                                                      final=dict(best_val_auc=ba, source=src, decision=dec, grad_accum=acc)), indent=1))
with open(G / 'jobs.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    subprocess.run([str(PY), str(B / 'code/make_jobs_gcca_main.py'), 'add'], check=True, stdout=log, stderr=subprocess.STDOUT)
(D / 'FILL_DONE').write_text(time.strftime('%F %T')); say('done', dec, ba)
