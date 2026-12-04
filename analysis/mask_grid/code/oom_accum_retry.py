#!/usr/bin/env python3
# [Instruction 36: unchanged copy of instr35/code/oom_accum_retry_cls.py (generic: params path substituted in the command)]
"""[Instruction 35 copy of stageB/code/oom_accum_retry.py: up to 3 accumulation retries (B/2 x 2, B/4 x 4, B/8 x 8,
effective batch kept) instead of one; every attempt is logged.]
[Instruction 25 (stage B) copy of revision/code/v3_oom_retry.py: on CUDA OOM the retry keeps the effective batch: batch_size
halved AND grad_accum 2 (params key read by train_reg_B.py), once (256 -> 128 x 2); a second OOM ends it.]
Original: Instruction 11 (v3): run one training command; if it fails with CUDA out-of-memory, halve batch_size only (user
decision 2026-11-23) and run again, at most twice (e.g. 256 -> 128 -> 64). Every other value is unchanged.
  v3_oom_retry.py PARAMS_JSON RUN_DIR LOG_JSON -- COMMAND...
PARAMS_JSON must appear verbatim in COMMAND; the retry writes PARAMS_JSON with suffix _bs<N>.json and substitutes it.
A failed attempt's run dir is moved to <RUN_DIR>.oom_bs<old> (never deleted). LOG_JSON records every attempt.
Exit code = that of the last attempt (non-OOM failures are not retried here; the queue retries them)."""
import json, shutil, subprocess, sys, time
from pathlib import Path

OOM = ('torch.OutOfMemoryError', 'CUDA out of memory', 'CUDA error: out of memory')


def main():
    i = sys.argv.index('--')
    params, run_dir, log_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cmd = ' '.join(sys.argv[i + 1:])
    assert str(params) in cmd, 'params path not in command'
    cur, hist = params, []
    log_json.parent.mkdir(parents=True, exist_ok=True)
    bs0 = json.loads(params.read_text())['best_params']['batch_size']
    for attempt in range(4):
        c = cmd.replace(str(params), str(cur))
        t0 = time.time()
        p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            tail.append(line); tail = tail[-200:]
        rc = p.wait()
        bs = json.loads(cur.read_text())['best_params']['batch_size']
        oom = rc != 0 and any(any(s in l for s in OOM) for l in tail)
        hist.append(dict(attempt=attempt + 1, params=str(cur), batch_size=bs, rc=rc, oom=oom, seconds=round(time.time() - t0)))
        k = 2 ** (attempt + 1)
        if not oom or attempt == 3 or bs0 % k:
            break
        if run_dir.exists():
            dst = Path(f'{run_dir}.oom_bs{bs}')
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(run_dir), str(dst))
        d = json.loads(params.read_text())
        d['best_params']['batch_size'] = bs0 // k; d['grad_accum'] = k
        d['note_oom'] = f'batch_size {bs0} -> {bs0 // k} x {k} gradient accumulation after CUDA OOM (instruction 35); other values unchanged'
        cur = log_json.with_name(f'{log_json.stem}_params_bs{bs0 // k}x{k}.json')
        cur.write_text(json.dumps(d, indent=2))
        print(f'[oom_accum_retry] OOM at batch_size {bs}; retry with {bs0 // k} x {k} accumulation ({cur.name})', flush=True)
    if len(hist) > 1 or hist[-1]['oom']:
        log_json.write_text(json.dumps(hist, indent=1))
    sys.exit(hist[-1]['rc'])


if __name__ == '__main__':
    main()
