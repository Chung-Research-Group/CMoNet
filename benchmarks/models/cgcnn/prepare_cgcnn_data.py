#!/usr/bin/env python3
"""
prepare_cgcnn_data.py
--------------------------------------------------------------------
[KO] CGCNN 이 읽을 수 있는 형태로 데이터 디렉터리를 만든다.

     CGCNN 의 CIFData 는 root_dir 안에서 다음을 찾는다.
         id_prop.csv      (mof_id, target) 두 열, 헤더 없음
         atom_init.json   원자 초기 특성 사전
         <mof_id>.cif     구조 파일

     CIF 는 복사하지 않고 심볼릭 링크로 건다. 2,611개를 복제할 이유가 없다.

[EN] Builds the directory layout CGCNN's CIFData expects: id_prop.csv,
     atom_init.json and one CIF per entry (symlinked, not copied).

사용법 / Usage
    python prepare_cgcnn_data.py \\
        --cif_dir      ../2_MEFNet_training/data/cifs \\
        --label_file   ../2_MEFNet_training/data/splits/labels_KH_Label_binary.csv \\
        --split_file   ../2_MEFNet_training/data/splits/split.json \\
        --atom_init    cgcnn/data/sample-classification/atom_init.json \\
        --outdir       data/cgcnn_root
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build a CGCNN-compatible data directory",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cif_dir", required=True)
    p.add_argument("--label_file", required=True,
                   help="mof_id 와 라벨 열을 가진 CSV (헤더 있음)")
    p.add_argument("--split_file", required=True,
                   help="train/val/test 목록이 든 split.json")
    p.add_argument("--atom_init", required=True,
                   help="CGCNN 저장소의 atom_init.json")
    p.add_argument("--outdir", default="data/cgcnn_root")
    p.add_argument("--id_col", default="mof_id")
    p.add_argument("--label_col", default=None,
                   help="생략하면 id_col 이 아닌 첫 번째 열을 쓴다")
    p.add_argument("--copy", action="store_true",
                   help="심볼릭 링크 대신 복사한다 (파일시스템이 링크를 막을 때)")
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 라벨 ----------
    with open(args.label_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"[STOP] 라벨 파일이 비었습니다: {args.label_file}")
        return 2
    cols = list(rows[0].keys())
    if args.id_col not in cols:
        print(f"[STOP] '{args.id_col}' 열이 없습니다. 있는 열: {cols}")
        return 2
    label_col = args.label_col or next(c for c in cols if c != args.id_col)
    print(f"라벨 파일  {len(rows)}행,  id='{args.id_col}',  label='{label_col}'")

    labels = {r[args.id_col]: r[label_col] for r in rows}

    # ---------- split ----------
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    wanted = []
    for k in ("train", "val", "test"):
        if k not in split:
            print(f"[STOP] split.json 에 '{k}' 가 없습니다")
            return 2
        wanted += list(split[k])
    print(f"split      train {len(split['train'])} / "
          f"val {len(split['val'])} / test {len(split['test'])}"
          f"  = {len(wanted)}")

    dup = len(wanted) - len(set(wanted))
    if dup:
        print(f"[STOP] split 에 중복된 id 가 {dup}개 있습니다")
        return 2

    # ---------- CIF 연결 ----------
    cif_dir = Path(args.cif_dir).resolve()
    missing, linked = [], 0
    for mid in wanted:
        src = cif_dir / f"{mid}.cif"
        if not src.exists():
            missing.append(mid)
            continue
        dst = out / f"{mid}.cif"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.copy:
            shutil.copy(src, dst)
        else:
            os.symlink(src, dst)
        linked += 1
    if missing:
        print(f"[STOP] CIF 를 찾지 못한 구조 {len(missing)}개")
        for m in missing[:5]:
            print(f"        {m}")
        return 2
    print(f"CIF        {linked}개 {'복사' if args.copy else '링크'} 완료")

    # ---------- id_prop.csv ----------
    # [KO] CGCNN 은 헤더 없는 두 열 CSV 를 기대한다. 순서는 무관하지만
    #      split 순서대로 써 두면 나중에 인덱스를 맞추기 쉽다.
    # [EN] CGCNN expects a headerless two-column CSV.
    no_label = [m for m in wanted if m not in labels]
    if no_label:
        print(f"[STOP] 라벨이 없는 구조 {len(no_label)}개: {no_label[:5]}")
        return 2

    with open(out / "id_prop.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for mid in wanted:
            w.writerow([mid, labels[mid]])
    print(f"id_prop.csv  {len(wanted)}행")

    # ---------- atom_init.json ----------
    shutil.copy(args.atom_init, out / "atom_init.json")
    print(f"atom_init.json  복사 완료")

    # ---------- 라벨 분포 ----------
    from collections import Counter
    for name in ("train", "val", "test"):
        c = Counter(labels[m] for m in split[name])
        tot = sum(c.values())
        dist = "  ".join(f"{k}:{v} ({100*v/tot:.1f}%)" for k, v in sorted(c.items()))
        print(f"  {name:5s} {tot:5d}   {dist}")

    print()
    print(f"완료: {out}/")
    print("  CGCNN 의 CIFData(root_dir) 에 이 경로를 주면 된다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
