#!/usr/bin/env python3
"""Step 4. Reduced formula of each CIF (pymatgen), used by the formula key of step 5.

  python scripts/dataset/step4_formula.py --cif_dir core/ASR --ids work/filtered/labels.csv --out work/formula.csv

--ids: a CSV whose first column holds the structure ids (default: all CIFs in --cif_dir).
Output columns: coreid, reduced_formula, natoms, error.
"""
import argparse
import csv
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

CIF_DIR = None


def formula(cid):
    """Reduced formula and number of atoms of one structure."""
    warnings.filterwarnings('ignore')
    from pymatgen.core import Structure
    try:
        s = Structure.from_file(str(CIF_DIR / f'{cid}.cif'))
        return dict(coreid=cid, reduced_formula=s.composition.reduced_formula, natoms=len(s), error='')
    except Exception as e:  # noqa: BLE001
        return dict(coreid=cid, reduced_formula='', natoms='', error=f'{type(e).__name__}: {e}'[:300])


def init(d):
    """Set the CIF folder in a worker process."""
    global CIF_DIR
    CIF_DIR = Path(d)


def main():
    """Reduced formula of every structure."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cif_dir', required=True)
    p.add_argument('--ids', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    if a.ids:
        with open(a.ids, encoding='utf-8') as f:
            ids = [r[0] for r in list(csv.reader(f))[1:] if r]
    else:
        ids = sorted(c.stem for c in Path(a.cif_dir).glob('*.cif'))
    missing = [i for i in ids if not (Path(a.cif_dir) / f'{i}.cif').is_file()]
    if missing:
        sys.exit(f'{len(missing)} CIF files missing in {a.cif_dir}, e.g. {missing[:3]}')
    with Pool(a.workers, initializer=init, initargs=(a.cif_dir,)) as pool:
        rows = list(pool.imap(formula, ids, chunksize=8))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['coreid', 'reduced_formula', 'natoms', 'error'])
        w.writeheader(); w.writerows(rows)
    n_err = sum(1 for r in rows if r['error'])
    print(f'{len(rows)} structures, {n_err} errors -> {a.out}')
    if n_err:
        sys.exit(1)


if __name__ == '__main__':
    main()
