"""Out-of-memory (OOM) handling for the hyperparameter search.

A trial that runs out of GPU memory is not scored 0: OOMTrial is raised and Optuna records the trial as failed, so the
sampler does not learn the setting as a poor one; its parameters are written to <output>/oom_trials.json. Other errors
keep the trial value 0.0. If more than MAX_OOM trials of a study run out of memory, the process exits with code 75 so
that the study can be resumed on a larger GPU (--resume keeps the stored trials).
"""
import json, sys
from pathlib import Path

MAX_OOM = 10
STOP_AFTER_OOM = False   # set by --stop_after_oom: exit 76 after the first OOM


class OOMTrial(Exception):
    pass


def is_oom(e):
    """True if the exception is a GPU out-of-memory error."""
    s = f'{type(e).__name__}: {e}'.lower()
    return 'out of memory' in s or 'outofmemory' in s or 'cuda error: out of memory' in s or 'cudnn_status_alloc_failed' in s


def record(output, trial_number, params, e):
    """Record a trial that ran out of GPU memory."""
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
    """Trials still to run."""
    return max(0, n_trials - len(study.trials))
