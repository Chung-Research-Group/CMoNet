#!/usr/bin/env python3
"""[revision/code/features copy: imports the R18-fixed grid_core next to it; otherwise unchanged]
R03/R09/R54: fixed 0.5 A Ewald grids with Zeo++-radius + 1.4 A probe accessibility mask.

One .npz per structure:
  grid        float32 (4, n1, n2, n3)  phi, Ex, Ey, Ez (raw, not standardised); inaccessible = 0
  accessible  bool    (n1, n2, n3)
  lattice (3,3), n (3,), spacing (3,), probe, radii_source (json), ewald_config (json),
  gen_seconds (wall, single process with BLAS threads = 1), cpu_seconds, mof_id, n_atoms
"""
from __future__ import annotations

import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(legacy('revision/code/features')))
import grid_core as G  # noqa: E402

PROBE = 1.4
SPACING = 0.5
PATCH = 5


def patch_counts(acc: np.ndarray):
    n = np.array(acc.shape)
    m = -(-n // PATCH)
    pad = np.zeros(m * PATCH, dtype=bool)
    pad[: n[0], : n[1], : n[2]] = acc
    any_acc = pad.reshape(m[0], PATCH, m[1], PATCH, m[2], PATCH).any(axis=(1, 3, 5))
    return int(np.prod(m)), int(any_acc.sum())


def build_one(cif_path: str, out_path: str | None, factor: int = 1, chunk_size: int = 512):
    """Compute (grid, accessible, meta, stats). If out_path given, save .npz atomically."""
    t0, c0 = time.time(), time.process_time()
    radii, rsrc = G.load_radii()
    s, q = G.load_structure_and_charges(cif_path)
    n, spacing = G.grid_shape(s, SPACING, factor)
    fp = G.fixed_fractional_points(n)
    acc_flat, dmin = G.accessibility_mask(s, fp, radii, PROBE)
    t_mask = time.time() - t0
    cfg = G.EwaldGridConfig(grid_size=-1, alpha=0.25, real_nmax=1, recip_hmax="auto",
                            normalize=False, chunk_size=chunk_size)
    vals, einfo = G.ewald_at_points(s, q, fp[acc_flat], cfg)
    grid = np.zeros((4, fp.shape[0]), dtype=np.float32)
    grid[:, acc_flat] = vals.astype(np.float32)
    grid = grid.reshape(4, *n)
    acc = acc_flat.reshape(*n)
    gen_s, cpu_s = time.time() - t0, time.process_time() - c0

    ecfg = {k: v for k, v in asdict(cfg).items() if k not in ("grid_size", "normalize")}
    ecfg.update(einfo, channels=["phi", "Ex", "Ey", "Ez"], units="phi: V (eV/e), E: V/A",
                charges="PACMAN charges from CIF _atom_site_charge",
                source="copy of MEFNet_package/code/3_features/physics/ewald_grid_generator.py")
    n_acc = int(acc_flat.sum())
    n_patch, n_patch_acc = patch_counts(acc)
    stats = dict(mof_id=Path(cif_path).stem, n_atoms=len(s),
                 n1=int(n[0]), n2=int(n[1]), n3=int(n[2]),
                 spacing1=float(spacing[0]), spacing2=float(spacing[1]), spacing3=float(spacing[2]),
                 n_points=int(fp.shape[0]), n_accessible=n_acc,
                 frac_accessible=n_acc / fp.shape[0],
                 n_patches=n_patch, n_patches_accessible=n_patch_acc,
                 n_acc_within_075=int((dmin[acc_flat] < 0.75).sum()),
                 min_dist_accessible=float(dmin[acc_flat].min()) if n_acc else float("nan"),
                 mask_seconds=round(t_mask, 3), gen_seconds=round(gen_s, 3), cpu_seconds=round(cpu_s, 3))
    if out_path is not None:
        tmp = out_path + ".tmp.npz"
        np.savez(tmp, grid=grid, accessible=acc,
                 lattice=np.asarray(s.lattice.matrix, dtype=np.float64),
                 n=n.astype(np.int64), spacing=spacing.astype(np.float64),
                 probe=np.float64(PROBE), radii_source=json.dumps(rsrc),
                 ewald_config=json.dumps(ecfg), gen_seconds=np.float64(gen_s),
                 cpu_seconds=np.float64(cpu_s), mof_id=Path(cif_path).stem,
                 n_atoms=np.int64(len(s)))
        os.replace(tmp, out_path)
    return grid, acc, stats


def _worker(task):
    cif, out = task
    try:
        _, _, st = build_one(cif, out)
        return True, st
    except Exception as exc:  # record, never skip silently
        return False, {"mof_id": Path(cif).stem, "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cif_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--stats_csv", required=True)
    p.add_argument("--failed_csv", required=True)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--scan_csv", default=None, help="for largest-first ordering")
    a = p.parse_args()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cifs = sorted(Path(a.cif_dir).glob("*.cif"))
    if a.only:
        cifs = [c for c in cifs if c.stem in set(a.only)]
    if a.scan_csv:
        import pandas as pd
        sc = pd.read_csv(a.scan_csv).set_index("mof_id")
        cost = (sc.n1 * sc.n2 * sc.n3 * sc.n_atoms).to_dict()
        cifs.sort(key=lambda c: -cost.get(c.stem, 0))
    tasks = [(str(c), str(out / f"{c.stem}.npz")) for c in cifs]
    print(f"[start] {time.strftime('%F %T')} structures={len(tasks)} workers={a.workers} "
          f"spacing={SPACING} probe={PROBE}", flush=True)

    rows, fails = [], []
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            ok, st = f.result()
            (rows if ok else fails).append(st)
            if not ok:
                print(f"  [FAIL] {st['mof_id']}: {st['error']}", flush=True)
            if i % 50 == 0 or i == len(tasks) or i <= 5:
                el = time.time() - t_start
                print(f"  {i}/{len(tasks)} elapsed {el/60:.1f} min ok={len(rows)} fail={len(fails)}", flush=True)
    total = time.time() - t_start
    rows.sort(key=lambda r: r["mof_id"])
    with open(a.stats_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(a.failed_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["mof_id", "error", "traceback"]); w.writeheader(); w.writerows(fails)
    print(f"[done] {time.strftime('%F %T')} ok={len(rows)} fail={len(fails)} wall={total:.1f}s "
          f"sum_gen={sum(r['gen_seconds'] for r in rows):.1f}s", flush=True)


if __name__ == "__main__":
    main()
