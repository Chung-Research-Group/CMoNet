#!/usr/bin/env python3
"""Pre-compute the CGCNN neighbour lists once and store them on disk.

CGCNN's CIFData parses the CIF and searches the neighbours (get_all_neighbors) on every access, i.e. for every
structure in every epoch. The cache stores, per structure, the atomic numbers (N,), neighbour distances (N, M) and
neighbour indices (N, M); atom features and the Gaussian expansion are rebuilt on load (cheap table look-ups and vector
operations). The neighbour rule is that of CIFData; radius, max_num_nbr, dmin and step are written to meta.json and
checked when the cache is used, because a different setting needs a new cache.

Usage
    python cache_graphs.py --data_root data/inputs/bench/cgcnn_root --workers 32
    python cache_graphs.py --data_root data/inputs/bench/cgcnn_root --workers 32 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def _pin_threads():
    """One thread per process for the numerical libraries."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"


_pin_threads()


def _worker(task):
    """Neighbour list of one structure, with the rule of CIFData.__getitem__ (cgcnn/data.py): an atom with fewer
       than max_num_nbr neighbours gets index 0 and distance radius + 1 for the missing ones, as in the original.
    """
    cif_path, out_path, radius, max_num_nbr = task
    _pin_threads()
    try:
        from pymatgen.core import Structure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            crystal = Structure.from_file(cif_path)

        atomic_numbers = np.array([site.specie.number for site in crystal],
                                  dtype=np.int16)

        all_nbrs = crystal.get_all_neighbors(radius, include_index=True)
        all_nbrs = [sorted(nbrs, key=lambda x: x[1]) for nbrs in all_nbrs]

        nbr_idx, nbr_dist = [], []
        short = 0
        for nbr in all_nbrs:
            if len(nbr) < max_num_nbr:
                short += 1
                nbr_idx.append(list(map(lambda x: x[2], nbr))
                               + [0] * (max_num_nbr - len(nbr)))
                nbr_dist.append(list(map(lambda x: x[1], nbr))
                                + [radius + 1.0] * (max_num_nbr - len(nbr)))
            else:
                nbr_idx.append(list(map(lambda x: x[2], nbr[:max_num_nbr])))
                nbr_dist.append(list(map(lambda x: x[1], nbr[:max_num_nbr])))

        np.savez(out_path,
                 atomic_numbers=atomic_numbers,
                 nbr_dist=np.asarray(nbr_dist, dtype=np.float64),
                 nbr_fea_idx=np.asarray(nbr_idx, dtype=np.int32))
        return (Path(cif_path).stem, True, len(crystal), short, "")
    except Exception as exc:                            # noqa: BLE001
        return (Path(cif_path).stem, False, 0, 0, f"{type(exc).__name__}: {exc}")


def main() -> int:
    """Compute and store the neighbour lists of all structures."""
    p = argparse.ArgumentParser(
        description="Pre-compute CGCNN neighbour lists",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data_root", default="data/inputs/bench/cgcnn_root",
                   help="folder with id_prop.csv and the CIFs")
    p.add_argument("--cache_dir", default=None,
                   help="default: <data_root>/_graph_cache")
    p.add_argument("--workers", type=int, default=0,
                   help="0 = 3/4 of the CPU cores")
    # must equal the defaults of CGCNN CIFData
    p.add_argument("--radius", type=float, default=8.0)
    p.add_argument("--max_num_nbr", type=int, default=12)
    p.add_argument("--dmin", type=float, default=0.0)
    p.add_argument("--step", type=float, default=0.2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    root = Path(args.data_root)
    cache = Path(args.cache_dir) if args.cache_dir else root / "_graph_cache"
    cache.mkdir(parents=True, exist_ok=True)

    id_prop = root / "id_prop.csv"
    if not id_prop.exists():
        print(f"[STOP] {id_prop} not found; run prepare_cgcnn_data.py first")
        return 2
    import csv
    with open(id_prop, encoding="utf-8") as f:
        ids = [r[0] for r in csv.reader(f) if r]
    print(f"{len(ids)} structures")

    tasks = []
    skipped = 0
    for mid in ids:
        out = cache / f"{mid}.npz"
        if args.resume and out.exists():
            skipped += 1
            continue
        cif = root / f"{mid}.cif"
        if not cif.exists():
            print(f"[STOP] CIF not found: {cif}")
            return 2
        tasks.append((str(cif), str(out), args.radius, args.max_num_nbr))
    if skipped:
        print(f"  --resume : {skipped} skipped, {len(tasks)} left")

    workers = args.workers or max(1, (os.cpu_count() or 4) * 3 // 4)
    print(f"{workers} workers   radius={args.radius}  max_num_nbr={args.max_num_nbr}")
    print("=" * 60)

    ok, failed, short_total = 0, [], 0
    t0 = time.time()
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                name, good, natom, short, err = fut.result()
                if good:
                    ok += 1
                    short_total += short
                else:
                    failed.append((name, err))
                    print(f"  [FAIL] {name}: {err}")
                if i % 200 == 0 or i == len(tasks):
                    el = time.time() - t0
                    rate = i / max(el, 1e-9)
                    print(f"  {i}/{len(tasks)}  elapsed {el/60:.1f} min  "
                          f"remaining {(len(tasks)-i)/max(rate,1e-9)/60:.1f} min")

    total = time.time() - t0
    print("=" * 60)
    print(f"done {ok}   failed {len(failed)}   {total/60:.1f} min")
    if short_total:
        print(f"  {short_total:,} atoms with fewer than {args.max_num_nbr} neighbours "
              f"(padded with index 0, as in the original CGCNN)")

    # settings are stored and checked at training time; any difference invalidates the cache
    meta = {"radius": args.radius, "max_num_nbr": args.max_num_nbr,
            "dmin": args.dmin, "step": args.step,
            "n_structures": ok + skipped}
    (cache / "meta.json").write_text(json.dumps(meta, indent=2),
                                     encoding="utf-8")

    size = sum(f.stat().st_size for f in cache.glob("*.npz"))
    print(f"cache: {cache}   {size/1e6:.0f} MB")
    print()
    print("pass this folder to train_cgcnn.py with --graph_cache:")
    print(f"  python train_cgcnn.py ... --graph_cache {cache}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
