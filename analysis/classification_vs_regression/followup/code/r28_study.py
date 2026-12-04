#!/usr/bin/env python3
"""Instruction 35 follow-up: R28 rule for one study, as stage B (stageB/code/fill_B.py step 2):
best lr or weight_decay of the 100-COMPLETE study in the outer 5 % of the log10 range (fr <= 0.05 or >= 0.95) -> that bound
widened by one decade (x10), new study followup/tuning/r28/<STUDY>/ filled to 50 COMPLETE trials (TPE seed 42, same search
space otherwise, same OOM handling as the study's tuner copy); adopted only if its best validation ROC-AUC is higher.
Writes followup/tuning/choice/<STUDY>.json (decision, before/after val AUC, chosen best_params.json content).
Stop rules: base study < 100 COMPLETE or R28 study < 50 COMPLETE -> choice 'stop' and exit 3.
  r28_study.py STUDY [--plan]      (--plan: print flags only, run nothing)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, math, re, shlex, subprocess, sys, time
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup'); H = F.parent
RNG = {'lr': (3e-5, 1e-3), 'weight_decay': (1e-4, 1.0)}
RETUNED = ('tune_C_cgcnn_f2', 'tune_C_cgcnn_f4')     # re-tuned from scratch in the follow-up


def base_dir(st):
    return (F if st in RETUNED else H) / 'tuning/studies' / st


def flags_of(bp):
    extra, flags = [], []
    for p, (lo, hi) in RNG.items():
        fr = (math.log10(bp[p]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        if fr <= 0.05 or fr >= 0.95:
            lo2, hi2 = (lo / 10, hi) if fr <= 0.05 else (lo, hi * 10)
            extra += ['--lr_range' if p == 'lr' else '--wd_range', repr(lo2), repr(hi2)]
            flags.append(dict(param=p, side='low' if fr <= 0.05 else 'high', fr=round(fr, 4), best=bp[p], new_range=[lo2, hi2]))
    return extra, flags


def r28_command(st, extra):
    line = next(l.rstrip('\n').split('\t') for l in open(H / 'jobs.tsv') if l.split('\t')[0] == st)
    cmd = line[4].split(' && ', 2)[2]                    # drop 'rm -rf DIR && mkdir -p DIR && '
    old, new = str(H / 'tuning/studies' / st), str(F / 'tuning/r28' / st)
    assert cmd.count(old) >= 3, cmd
    cmd = cmd.replace(old, new)
    if '/code/cgcnn_tune_cls.py' in cmd:
        cmd = cmd.replace(str(H / 'code/cgcnn_tune_cls.py'), str(F / 'code/cgcnn_tune_cls_fu.py'))
        if 'PYTORCH_CUDA_ALLOC_CONF' not in cmd:
            cmd = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ' + cmd
    else:
        cmd = cmd.replace(str(H / 'code/tune_cls_fold.py'), str(F / 'code/tune_cls_fold_r28.py'))
    assert '--n_trials 100 --n_complete 100' in cmd
    cmd = cmd.replace('--n_trials 100 --n_complete 100', '--n_trials 50 --n_complete 50')
    a, b = cmd.rsplit(' > ', 1)
    return f'{a} {" ".join(extra)} > {b}'


def main():
    st = sys.argv[1]; plan = '--plan' in sys.argv
    D = base_dir(st); b = json.loads((D / 'best_params.json').read_text())
    out = F / 'tuning/choice' / f'{st}.json'; out.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(study=st, base_dir=str(D), base_n_complete=b.get('n_complete'), base_n_fail=b.get('n_fail'),
               base_best_val_auc=b['best_val_auc'], base_best_trial=b['best_trial'])
    if b.get('n_complete', 0) < 100:
        rec.update(decision='stop: base study < 100 COMPLETE', stop=True)
        if not plan:
            out.write_text(json.dumps(rec, indent=1))
        print(rec['decision']); sys.exit(3)
    extra, flags = flags_of(b['best_params']); rec.update(flags=flags, r28=None)
    print(st, 'R28 flags:', flags or 'none')
    if plan:
        return
    chosen, decision = b, 'base study best (no boundary flag)'
    if flags:
        R = F / 'tuning/r28' / st
        if R.exists():
            raise SystemExit(f'{R} exists; not overwritten')
        R.mkdir(parents=True); cmd = r28_command(st, extra); (R / 'command.txt').write_text(cmd + '\n')
        t0 = time.time(); rc = subprocess.call(cmd, shell=True, cwd=str(H / 'code'))
        rb = json.loads((R / 'best_params.json').read_text()) if (R / 'best_params.json').exists() else {}
        rec['r28'] = dict(rc=rc, dir=str(R), ranges=extra, n_complete=rb.get('n_complete'), n_fail=rb.get('n_fail'),
                          n_grad_accum=rb.get('n_grad_accum'), best_val_auc=rb.get('best_val_auc'),
                          best_trial=rb.get('best_trial'), best_params=rb.get('best_params'), hours=round((time.time() - t0) / 3600, 2))
        if rc != 0 or (rb.get('n_complete') or 0) < 50:
            rec.update(decision=f'stop: R28 study {rb.get("n_complete")} COMPLETE < 50 (rc {rc})', stop=True)
            out.write_text(json.dumps(rec, indent=1)); print(rec['decision']); sys.exit(3)
        if rb['best_val_auc'] > b['best_val_auc']:
            chosen, decision = rb, 'R28 widened range adopted (higher val AUC)'
        else:
            decision = 'R28 run, not adopted (val AUC not higher)'
    rec.update(decision=decision, stop=False, adopted=decision.startswith('R28 widened'), chosen_val_auc=chosen['best_val_auc'],
               chosen=chosen)
    out.write_text(json.dumps(rec, indent=1)); print(decision, chosen['best_val_auc'])


if __name__ == '__main__':
    main()
