#!/usr/bin/env python3
"""Reduced formula (pymatgen) of every CIF, used by the formula key of make_final_groups.py.
Package copy of the 'features' stage of cv5_work/dupcheck/dupcheck.py (same parsing; the duplicate-matching stages
are not needed for the paper and are left out).
  python -I code/1_grouping/formula_features.py [out.csv]   (default data/grouping/rebuild/formula_features.csv; NPROC=48)
Output columns: coreid, reduced_formula, natoms, density, vol_per_atom, niggli_a..gamma, error."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

PKG = legacy('MEFNet_package')
NPROC = int(os.environ.get("NPROC", "48"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / "data/grouping/rebuild/formula_features.csv"


def ids():
    return [r["coreid"] for r in csv.DictReader(open(PKG / "data/splits/legacy/split_assignment_old.csv", encoding="utf-8"))]


def feat(cid):
    warnings.filterwarnings("ignore")
    from pymatgen.core import Structure
    try:
        s = Structure.from_file(str(PKG / "data/cifs" / f"{cid}.cif"))
        lat = s.lattice.get_niggli_reduced_lattice()
        a, b, c = lat.abc
        al, be, ga = lat.angles
        return dict(coreid=cid, reduced_formula=s.composition.reduced_formula, natoms=len(s),
                    density=float(s.density), vol_per_atom=s.volume / len(s),
                    niggli_a=a, niggli_b=b, niggli_c=c, niggli_alpha=al, niggli_beta=be, niggli_gamma=ga, error="")
    except Exception as e:  # noqa: BLE001
        return dict(coreid=cid, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    t0 = time.time()
    with Pool(NPROC) as p:
        rows = list(p.imap(feat, ids(), chunksize=8))
    keys = ["coreid", "reduced_formula", "natoms", "density", "vol_per_atom", "niggli_a", "niggli_b", "niggli_c",
            "niggli_alpha", "niggli_beta", "niggli_gamma", "error"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} structures, {sum(1 for r in rows if r['error'])} errors, {time.time()-t0:.0f} s -> {OUT}")
