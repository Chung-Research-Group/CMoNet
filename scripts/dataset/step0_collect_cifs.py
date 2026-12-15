#!/usr/bin/env python3
"""Step 0. Copy the CoRE MOF 2024 ASR CIF files into one folder, named by CoRE ID (<coreid>.cif).

In the database the CIF of a structure is named after its 'refcode' column (e.g. WIFGUP_ASR_pacman.cif) and carries the
PACMAN partial charges in _atom_site_charge.

  python scripts/dataset/step0_collect_cifs.py --asr core/ASR_data.csv --core_dir core/CoREMOF2024DB --out work/cifs

--core_dir is searched recursively; only the computation-ready ASR folder is used when one exists (a path containing
'CR' and 'ASR'). Structures whose CIF is not found are listed in <out>_missing.csv.
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd


def main():
    """Copy the CIF file of every ASR structure to <coreid>.cif."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--asr', required=True)
    p.add_argument('--core_dir', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    d = pd.read_csv(a.asr, usecols=['coreid', 'refcode'])
    files = list(Path(a.core_dir).rglob('*.cif'))
    cr = [f for f in files if {'CR', 'ASR'} <= set(f.parts)]
    files = cr or files
    by_name = {}
    for f in files:
        if f.stem in by_name and by_name[f.stem] != f:
            sys.exit(f'two CIF files named {f.name}: {by_name[f.stem]} and {f}')
        by_name[f.stem] = f
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    missing = []
    for c, r in zip(d.coreid, d.refcode):
        f = by_name.get(r)
        if f is None:
            missing.append(dict(coreid=c, refcode=r)); continue
        shutil.copy2(f, out / f'{c}.cif')
    pd.DataFrame(missing, columns=['coreid', 'refcode']).to_csv(f'{out}_missing.csv', index=False)
    print(f'{len(d) - len(missing)} of {len(d)} CIF files copied to {out}; {len(missing)} not found ({out}_missing.csv)')


if __name__ == '__main__':
    main()
