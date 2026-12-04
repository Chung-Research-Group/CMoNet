#!/usr/bin/env python3
"""
cache_graphs.py
--------------------------------------------------------------------
[KO] CGCNN 이 매번 다시 하는 그래프 생성을 한 번만 하고 디스크에 저장한다.

     CGCNN 의 CIFData.__getitem__ 은 호출될 때마다 CIF 를 파싱하고
     get_all_neighbors 로 이웃을 찾는다. epoch 마다, 구조마다 반복되므로
     한 trial 에 20만 번 넘게 수행된다. 이것이 병목이다.

     MEFNet 은 그래프를 .npz 로 미리 만들어 두었으므로, 이 캐시를 쓰면
     두 모델의 데이터 로딩 조건이 같아진다. 비교의 공정성 측면에서도
     캐시를 쓰는 편이 맞다.

     저장하는 것 (원자 특성이나 가우시안 전개는 저장하지 않는다.
     둘 다 조회와 벡터 연산이라 값싸고, 파일 크기를 100배 줄일 수 있다.)

         atomic_numbers   (N,)      원자번호
         nbr_dist         (N, M)    이웃 거리
         nbr_fea_idx      (N, M)    이웃 인덱스

     CGCNN 의 CIFData 와 동일한 규칙으로 만든다. radius, max_num_nbr,
     dmin, step 이 다르면 캐시를 다시 만들어야 하므로 meta.json 에
     기록해 두고 학습 때 대조한다.

[EN] Pre-computes the neighbour lists that CGCNN's CIFData rebuilds on every
     access, and stores them on disk. Atom features and the Gaussian
     expansion are reconstructed on load — both are cheap and vectorised.

사용법 / Usage
    python cache_graphs.py --data_root data/cgcnn_root --workers 32
    python cache_graphs.py --data_root data/cgcnn_root --workers 32 --resume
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
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"


_pin_threads()


def _worker(task):
    """[KO] 구조 하나의 이웃 목록을 만든다.

           cgcnn/data.py 의 CIFData.__getitem__ 과 같은 규칙을 쓴다.
           이웃이 max_num_nbr 보다 적으면 인덱스를 0 으로, 거리를
           radius + 1 로 채운다. 이것이 원본 동작이다.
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
    p = argparse.ArgumentParser(
        description="Pre-compute CGCNN neighbour lists",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data_root", default="data/cgcnn_root",
                   help="id_prop.csv 와 CIF 가 있는 폴더")
    p.add_argument("--cache_dir", default=None,
                   help="생략하면 <data_root>/_graph_cache")
    p.add_argument("--workers", type=int, default=0,
                   help="0 이면 코어 수의 3/4")
    # [KO] CGCNN CIFData 의 기본값과 같아야 한다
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
        print(f"[STOP] {id_prop} 가 없습니다. prepare_cgcnn_data.py 를 먼저 실행하십시오")
        return 2
    import csv
    with open(id_prop, encoding="utf-8") as f:
        ids = [r[0] for r in csv.reader(f) if r]
    print(f"구조 {len(ids)}개")

    tasks = []
    skipped = 0
    for mid in ids:
        out = cache / f"{mid}.npz"
        if args.resume and out.exists():
            skipped += 1
            continue
        cif = root / f"{mid}.cif"
        if not cif.exists():
            print(f"[STOP] CIF 없음: {cif}")
            return 2
        tasks.append((str(cif), str(out), args.radius, args.max_num_nbr))
    if skipped:
        print(f"  --resume : {skipped}개 건너뜀, {len(tasks)}개 남음")

    workers = args.workers or max(1, (os.cpu_count() or 4) * 3 // 4)
    print(f"워커 {workers}개   radius={args.radius}  max_num_nbr={args.max_num_nbr}")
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
                    print(f"  {i}/{len(tasks)}  경과 {el/60:.1f}분  "
                          f"남은 예상 {(len(tasks)-i)/max(rate,1e-9)/60:.1f}분")

    total = time.time() - t0
    print("=" * 60)
    print(f"성공 {ok}   실패 {len(failed)}   {total/60:.1f}분")
    if short_total:
        print(f"  이웃이 {args.max_num_nbr}개 미만인 원자 {short_total:,}개 "
              f"(CGCNN 원본과 같이 0 으로 채웠다)")

    # [KO] 설정을 남겨 학습 때 대조한다. 하나라도 다르면 캐시를 못 쓴다.
    meta = {"radius": args.radius, "max_num_nbr": args.max_num_nbr,
            "dmin": args.dmin, "step": args.step,
            "n_structures": ok + skipped}
    (cache / "meta.json").write_text(json.dumps(meta, indent=2),
                                     encoding="utf-8")

    size = sum(f.stat().st_size for f in cache.glob("*.npz"))
    print(f"캐시: {cache}   {size/1e6:.0f} MB")
    print()
    print("학습 때 --graph_cache 로 이 경로를 주면 된다:")
    print(f"  python train_cgcnn.py ... --graph_cache {cache}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
