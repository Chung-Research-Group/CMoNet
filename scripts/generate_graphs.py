#!/usr/bin/env python3
"""Charged crystal graphs of CIF files (one <id>.npz per structure), as in the paper.

Each atom needs a partial charge in _atom_site_charge. Settings: 12 nearest neighbours within 8 A, Gaussian expansion of
the distance with a 0.2 A step (41 features), 92 atom features (cmonet/features/atom_init.json), unit cell volume.
Runs cmonet/features/generate_graphs.py.

Example:
    python scripts/generate_graphs.py --cif_dir examples/cifs --output_dir data/graphs
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--cif_dir', required=True)
p.add_argument('--output_dir', default='data/graphs')
p.add_argument('--max_num_nbr', type=int, default=12)
p.add_argument('--radius', type=float, default=8.0, help='neighbour cutoff, A')
p.add_argument('--limit', type=int, default=None, help='first N CIFs only')
a = p.parse_args()
cmd = [sys.executable, str(ROOT / 'cmonet/features/generate_graphs.py'), '--cif_dir', a.cif_dir,
       '--output_dir', a.output_dir, '--atom_init', str(ROOT / 'cmonet/features/atom_init.json'),
       '--max_num_nbr', str(a.max_num_nbr), '--radius', str(a.radius)]
if a.limit:
    cmd += ['--limit', str(a.limit)]
sys.exit(subprocess.call(cmd))
