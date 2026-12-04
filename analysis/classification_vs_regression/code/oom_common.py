# [instruction 35 copy of revision/stageB/code/oom_common.py; record_accum / record_error added at the end]
"""Instruction 20 supplement 2: out-of-memory handling for the stage B tuning scripts.
  * an OOM trial is not scored 0: OOMTrial is raised -> Optuna records the trial as FAIL (study.optimize(catch=...)), so
    TPE does not learn the setting as a bad one; its parameters go to <output>/oom_trials.json (re-run alone later)
  * other exceptions keep the original behaviour of the copied scripts (trial value 0.0)
  * more than MAX_OOM OOM trials in a study (10 % of 100) -> <output>/OOM10 is written and the process exits with 75;
    the queue job then re-runs the study on a whole GPU with --resume (stored trials kept, only the missing ones run)"""
import json, sys
from pathlib import Path

MAX_OOM = 10
STOP_AFTER_OOM = False   # instruction 24: re-run probes exit 76 after the first OOM


class OOMTrial(Exception):
    pass


def is_oom(e):
    s = f'{type(e).__name__}: {e}'.lower()
    return 'out of memory' in s or 'outofmemory' in s or 'cuda error: out of memory' in s or 'cudnn_status_alloc_failed' in s


def record(output, trial_number, params, e):
    p = Path(output) / 'oom_trials.json'
    d = json.loads(p.read_text()) if p.exists() else []
    d.append(dict(trial=trial_number, params=params, error=f'{type(e).__name__}: {str(e)[:300]}')); p.write_text(json.dumps(d, indent=1))
    if len(d) > MAX_OOM and not (Path(output) / 'OOM10').exists():   # once switched to a whole GPU, no second exit
        (Path(output) / 'OOM10').write_text(f'{len(d)} OOM trials\n')
        print(f'[OOM] {len(d)} OOM trials > {MAX_OOM}: exit 75 (study continues on a whole GPU with --resume)', flush=True)
        sys.exit(75)
    if STOP_AFTER_OOM:
        print('[OOM] re-run probe: exit 76', flush=True); sys.exit(76)


def remaining(study, n_trials):
    return max(0, n_trials - len(study.trials))


# instruction 35 (copy in instr35/code): logs of accumulation retries and non-OOM trial errors
def _append(output, name, row):
    p = Path(output) / name
    d = json.loads(p.read_text()) if p.exists() else []
    d.append(row); p.write_text(json.dumps(d, indent=1))


def record_accum(output, trial_number, params, k):
    _append(output, 'accum_trials.json', dict(trial=trial_number, params=params, grad_accum=k))


def record_error(output, trial_number, params, e):
    _append(output, 'error_trials.json', dict(trial=trial_number, params=params, error=f'{type(e).__name__}: {str(e)[:300]}'))
