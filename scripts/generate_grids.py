#!/usr/bin/env python3
"""Electrostatic grids of CIF files (one <id>.npz per structure), as in the paper.

Potential and field [phi, E_x, E_y, E_z] from the framework partial charges by Ewald summation (alpha = 0.25 1/A) on a
grid with 0.5 A spacing. Values are kept at the accessible points (farther than the atomic radius + 1.4 A from every
framework atom) and set to 0 elsewhere; the file also holds the accessibility mask. The values are raw; train.py
standardizes them with the statistics of the training structures. Runs cmonet/features/generate_grids_fixed05.py.
<output_dir>_stats.csv (grid size, accessible points, time) and <output_dir>_failed.csv are written next to the
output folder.

Example:
    python scripts/generate_grids.py --cif_dir examples/cifs --output_dir data/grids --workers 4
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--cif_dir', required=True)
p.add_argument('--output_dir', default='data/grids')
p.add_argument('--workers', type=int, default=4)
p.add_argument('--only', nargs='*', default=None, help='these ids only')
a = p.parse_args()
out = Path(a.output_dir)
cifs = sorted(Path(a.cif_dir).glob('*.cif'))
if not cifs:
    sys.exit(f'no CIF in {a.cif_dir}')
cmd = [sys.executable, str(ROOT / 'cmonet/features/generate_grids_fixed05.py'), '--cif_dir', a.cif_dir,
       '--out_dir', str(out), '--workers', str(a.workers),
       '--stats_csv', str(out.parent / f'{out.name}_stats.csv'),
       '--failed_csv', str(out.parent / f'{out.name}_failed.csv')]
if a.only:
    cmd += ['--only'] + a.only
sys.exit(subprocess.call(cmd))
