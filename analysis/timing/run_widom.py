#!/usr/bin/env python3
"""Table S21: Widom insertion time of water on the 30 structures (CPU 1 thread per run: OMP_NUM_THREADS=1, NumberOfThreads 1, taskset one core).
Per structure:
  stage 1  1,000 cycles (20 insertions per cycle, RASPA3 default) -> wall time per 1,000 cycles, K_H and its error
  stage 2  N = 1,000 * (e1 / 0.10)^2 rounded up to 1,000 (1/sqrt(N) scaling), run again from scratch (new seed);
           if the error is still > 10%, scale once more from that run (stage 3). Cap 100,000 cycles: above the cap
           only the extrapolated N and time are reported.
  relative error = RASPA3 '+/-' of the Henry coefficient (95% confidence half-width from 5 blocks, t(0.975,4) x SE)
                   divided by the Henry coefficient
  wall time = time.perf_counter around the raspa3 process (also RASPA's 'Total simulation time' is kept).
Runs PAR structures at a time, each pinned to its own core (cores 2 .. PAR+1).
Usage: python run_widom.py <work dir of prep_widom.py> <PAR> <raspa3 executable>
Output: widom_runs.csv (every run)."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
W, PAR, RASPA = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
S = pd.read_csv(H / 'raw/sample_30.csv')
CAP = 100_000


def run(m, cycles, tag, core):
    """One RASPA3 run of structure m with the given number of cycles."""
    src, d = W / m, W / m / tag
    d.mkdir(exist_ok=True)
    for f in ('framework.cif', 'force_field.json', 'water.json'):
        shutil.copy(src / f, d / f)
    sim = json.load(open(src / 'simulation.json')); sim['NumberOfCycles'] = cycles; sim['PrintEvery'] = max(cycles // 10, 1)
    json.dump(sim, open(d / 'simulation.json', 'w'), indent=1)
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}
    t = time.perf_counter()
    r = subprocess.run(['taskset', '-c', str(core), RASPA], cwd=d, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t
    out = (d / 'output/output_298_0.s0.txt').read_text() if (d / 'output/output_298_0.s0.txt').exists() else ''
    k = re.search(r'Average Henry coefficient:\s+(\S+) \+/-\s+(\S+) \[mol/kg/Pa\]', out)
    tt = re.search(r'Total simulation time:\s+(\S+) \[s\]', out)
    kh, err = (float(k.group(1)), float(k.group(2))) if k else (math.nan, math.nan)
    return dict(mof_id=m, stage=tag, cycles=cycles, wall_s=wall, raspa_total_s=float(tt.group(1)) if tt else math.nan,
                K_H=kh, K_H_err95=err, rel_err=err / kh if kh else math.nan, returncode=r.returncode, core=core)


def one(args):
    """All runs of one structure until the relative error is <= 10% (or the cap)."""
    i, m = args; core = 2 + i % PAR; rows = []
    r = run(m, 1000, 'c1000', core); rows.append(r); print(r, flush=True)
    for st in ('stage2', 'stage3'):
        last = rows[-1]
        if last['rel_err'] <= 0.10 and last['cycles'] >= 1000:
            break
        n = int(math.ceil(last['cycles'] * (last['rel_err'] / 0.10) ** 2 / 1000.0) * 1000)
        n = max(n, last['cycles'] + 1000)
        if n > CAP:
            rows.append(dict(mof_id=m, stage=st + '_extrapolated_only', cycles=n, wall_s=rows[0]['wall_s'] * n / 1000,
                             K_H=math.nan, K_H_err95=math.nan, rel_err=math.nan, returncode=-1, core=core)); break
        r = run(m, n, st, core); rows.append(r); print(r, flush=True)
    return rows


with ThreadPoolExecutor(PAR) as ex:
    allrows = [r for rs in ex.map(one, list(enumerate(S.mof_id))) for r in rs]
pd.DataFrame(allrows).to_csv(H / 'widom_runs.csv', index=False)
