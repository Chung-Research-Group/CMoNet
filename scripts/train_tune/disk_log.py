#!/usr/bin/env python3
"""Instruction 20: append free disk after a job to <base>/disk_log.tsv; below 10 GB write <queue_dir>/STOP.
Usage: disk_log.py BASE_DIR QUEUE_DIR NAME"""
import shutil, sys, time
from pathlib import Path
A, Q, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; free = shutil.disk_usage(A).free / 2 ** 30
new = not (A / 'disk_log.tsv').exists()
with open(A / 'disk_log.tsv', 'a') as f:
    f.write(('time\tjob\tfree_GB\n' if new else '') + f"{time.strftime('%F %T')}\t{run}\t{free:.2f}\n")
if free < 10:
    Q.mkdir(parents=True, exist_ok=True); (Q / 'STOP').write_text(f"{time.strftime('%F %T')} LOWDISK {free:.1f} GB after {run}\n")
