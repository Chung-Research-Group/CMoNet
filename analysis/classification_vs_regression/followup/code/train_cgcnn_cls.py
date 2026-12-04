# [Instruction 35 follow-up copy of benchmarks/models/cgcnn/train_cgcnn.py, made by make_train_cgcnn_cls.py: package path + --grad_accum only]
#!/usr/bin/env python3
"""
train_cgcnn.py
--------------------------------------------------------------------
[KO] CGCNN 을 MEFNet 과 동일한 프로토콜로 학습한다.

     CGCNN 저장소의 파일은 한 줄도 수정하지 않는다. 아키텍처가 원본과
     같음을 보증하기 위해서다. 대신 CGCNN 이 제공하는 두 가지만 가져다 쓴다.

         cgcnn.data.CIFData          CIF -> 그래프 (원본 그대로)
         cgcnn.data.collate_pool     배치 구성 (원본 그대로)
         cgcnn.model.CrystalGraphConvNet   모델 (원본 그대로)

     MEFNet 과 맞춘 것은 학습 절차 셋뿐이다.

     1. 데이터 분할        무작위 비율 -> 우리 그룹 기반 split.json
     2. 손실              NLLLoss -> 클래스 가중 x 그룹 가중 평균
     3. 평가              구조 단위 -> (group_id, label) 단위

     이 셋이 다르면 아키텍처가 아니라 프로토콜을 비교하게 된다.

[EN] Trains stock CGCNN under the MEFNet protocol. Nothing inside the cgcnn
     package is modified; only the split, the loss weighting and the metric
     aggregation are replaced so that the comparison isolates architecture.

사용법 / Usage
    python train_cgcnn.py --run_name cgcnn_s22 --seed 22
    python train_cgcnn.py --run_name cgcnn_s22 --seed 22 \\
        --atom_fea_len 128 --n_conv 4 --h_fea_len 256 --n_h 2 \\
        --lr 3e-4 --weight_decay 1e-3 --batch_size 128
"""

from __future__ import annotations

import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix)
from torch.utils.data import DataLoader, Subset
sys.path.insert(0, str(legacy('MEFNet_package/code/5_benchmarks/cgcnn')))   # instruction 35 follow-up copy: package folder (cgcnn/)

# [KO] CGCNN 저장소가 import 경로에 있어야 한다.
#      기본값은 이 파일 옆의 cgcnn/ 디렉터리.
# [EN] the cgcnn repository must be importable
try:
    from cgcnn.data import CIFData, collate_pool
    from cgcnn.model import CrystalGraphConvNet
except ImportError:
    print("[STOP] cgcnn 패키지를 import 하지 못했습니다.")
    print("       CGCNN 저장소를 이 파일과 같은 위치에 두거나")
    print("       PYTHONPATH 에 추가하십시오:")
    print("         git clone https://github.com/txie-93/cgcnn.git")
    print("         PYTHONPATH=.:cgcnn python train_cgcnn.py ...")
    raise


# ════════════════════════════════════════════════════════════════
# 0. 그래프 캐시
# ════════════════════════════════════════════════════════════════
class CachedCIFData(CIFData):
    """[KO] CIFData 와 같은 것을 돌려주되, 이웃 목록은 디스크에서 읽는다.

           원본 CIFData 는 __getitem__ 이 불릴 때마다 CIF 를 파싱하고
           get_all_neighbors 를 돌린다. epoch 마다 반복되므로 한 trial 에
           20만 회를 넘고, 이것이 학습 시간의 대부분을 차지한다.

           cache_graphs.py 가 미리 만들어 둔 (원자번호, 이웃거리, 이웃인덱스)
           를 읽어 원자 특성과 가우시안 전개만 그 자리에서 복원한다.
           둘 다 조회와 벡터 연산이라 값싸다.

           반환 형식과 값은 원본과 동일하다. 상속만 하고 __getitem__ 만
           바꾸므로 CGCNN 저장소는 여전히 수정하지 않는다.

    [EN] Same output as CIFData, but the neighbour list is read from disk
         instead of recomputed. Atom features and the Gaussian expansion are
         reconstructed on the fly; both are cheap.
    """

    def __init__(self, root_dir, cache_dir, **kw):
        super().__init__(root_dir, **kw)
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} 가 없습니다. cache_graphs.py 를 먼저 실행하십시오")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # [KO] 캐시를 만든 조건과 지금 조건이 다르면 조용히 틀린 그래프를
        #      쓰게 된다. 반드시 대조한다.
        for k, v in (("radius", self.radius),
                     ("max_num_nbr", self.max_num_nbr)):
            if abs(float(meta[k]) - float(v)) > 1e-9:
                raise ValueError(
                    f"캐시의 {k}={meta[k]} 가 현재 값 {v} 와 다릅니다. "
                    "cache_graphs.py 를 같은 설정으로 다시 실행하십시오")

        # [KO] 원자번호 -> 특성 벡터 조회표. 한 번만 만들어 두면
        #      atom_fea 복원이 배열 인덱싱 한 번으로 끝난다.
        # [EN] lookup table so atom features are one fancy-index away
        zs = sorted(self.ari._embedding.keys())
        dim = len(self.ari.get_atom_fea(zs[0]))
        lut = np.zeros((max(zs) + 1, dim), dtype=np.float32)
        for z in zs:
            lut[z] = self.ari.get_atom_fea(z)
        self._lut = lut

    def __getitem__(self, idx):
        cif_id, target = self.id_prop_data[idx]
        d = np.load(self.cache_dir / f"{cif_id}.npz")
        atom_fea = torch.Tensor(self._lut[d["atomic_numbers"]])
        nbr_fea = torch.Tensor(self.gdf.expand(d["nbr_dist"]))
        nbr_fea_idx = torch.LongTensor(d["nbr_fea_idx"].astype(np.int64))
        target = torch.Tensor([float(target)])
        return (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id


# ════════════════════════════════════════════════════════════════
# 1. 재현성
# ════════════════════════════════════════════════════════════════
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ════════════════════════════════════════════════════════════════
# 2. 그룹 정보
# ════════════════════════════════════════════════════════════════
def load_groups(path: str):
    """[KO] split_assignment.csv 에서 coreid -> group_id 를 읽는다.
    [EN] map each structure id to its duplicate group."""
    import csv
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} 가 비었습니다")
    cols = rows[0].keys()
    id_col = "coreid" if "coreid" in cols else "mof_id"
    if id_col not in cols or "group_id" not in cols:
        raise ValueError(f"{path} 에 '{id_col}' 또는 'group_id' 열이 없습니다. "
                         f"있는 열: {list(cols)}")
    return {r[id_col]: str(r["group_id"]) for r in rows}


def group_weights(ids, labels, groups):
    """[KO] 각 구조에 1/(자기 단위 크기) 를 준다.

           단위는 (group_id, label) 이다. 같은 물질의 중복 구조가 라벨을
           달리 가지는 경우가 있으므로 라벨까지 묶는다. 예를 들어 수축·팽창
           상태가 모두 수록된 유연 골격이 그렇다.

           결과적으로 어떤 단위든 가중치 합이 정확히 1 이 되고, 25번 수록된
           물질이 gradient 를 지배하지 못한다.

    [EN] weight 1/n for each structure, n = size of its (group, label) unit.
    """
    from collections import Counter
    keys = [f"{groups.get(i, i)}__{int(l)}" for i, l in zip(ids, labels)]
    cnt = Counter(keys)
    return np.array([1.0 / cnt[k] for k in keys], dtype=np.float64), keys


# ════════════════════════════════════════════════════════════════
# 3. 지표 — MEFNet 의 compute_metrics 와 같은 정의
# ════════════════════════════════════════════════════════════════
def per_class(y_true, y_pred, prefix=""):
    out = {}
    for cls, name in ((0, "weak"), (1, "strong")):
        out[f"{prefix}precision_{name}"] = float(
            precision_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}recall_{name}"] = float(
            recall_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}f1_{name}"] = float(
            f1_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}support_{name}"] = int((np.asarray(y_true) == cls).sum())
    out[f"{prefix}f1_macro"] = float(f1_score(y_true, y_pred, average="macro"))
    return out


@torch.no_grad()
def evaluate(model, loader, device, groups):
    """[KO] 구조 단위와 물질 단위 지표를 함께 낸다.

           물질 단위는 같은 (group_id, label) 안의 예측 확률을 평균낸 뒤
           지표를 계산한다. 지표를 평균내는 것이 아니라 확률을 평균낸다.
    [EN] structure-level and material-level metrics; probabilities are
         averaged within a unit before scoring.
    """
    model.eval()
    probs, labels, ids = [], [], []
    for inputs, target, cif_ids in loader:
        x = [inputs[0].to(device), inputs[1].to(device),
             inputs[2].to(device), [c.to(device) for c in inputs[3]]]
        out = model(*x)                       # log-softmax
        p = torch.exp(out)[:, 1]              # class-1 확률
        probs.append(p.cpu().numpy())
        labels.append(target.view(-1).numpy())
        ids += list(cif_ids)
    probs = np.concatenate(probs)
    labels = np.concatenate(labels).astype(int)

    m = {
        "auc_structure": float(roc_auc_score(labels, probs)),
        "accuracy_structure": float(accuracy_score(labels, probs >= 0.5)),
        "f1_weighted_structure": float(
            f1_score(labels, probs >= 0.5, average="weighted")),
        "n_structures": int(len(labels)),
    }

    keys = np.array([f"{groups.get(i, i)}__{l}" for i, l in zip(ids, labels)])
    uniq = np.unique(keys)
    g_prob = np.array([probs[keys == k].mean() for k in uniq])
    g_label = np.array([labels[keys == k][0] for k in uniq])
    g_pred = (g_prob >= 0.5).astype(int)

    m.update({
        "auc_material": float(roc_auc_score(g_label, g_prob)),
        "accuracy_material": float(accuracy_score(g_label, g_pred)),
        "f1_weighted_material": float(
            f1_score(g_label, g_pred, average="weighted")),
        "n_materials": int(len(uniq)),
    })
    m.update(per_class(g_label, g_pred, prefix="mat_"))
    m["_probs"] = probs
    m["_labels"] = labels
    m["_ids"] = ids
    m["_keys"] = keys
    return m


# ════════════════════════════════════════════════════════════════
# 4. 학습
# ════════════════════════════════════════════════════════════════
def build(args, dataset, device):
    """[KO] CGCNN 모델을 원본 그대로 만든다. 인자만 우리가 정한다."""
    structures, _, _ = dataset[0]
    orig_atom_fea_len = structures[0].shape[-1]
    nbr_fea_len = structures[1].shape[-1]
    model = CrystalGraphConvNet(
        orig_atom_fea_len, nbr_fea_len,
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_h,
        classification=True,
    ).to(device)
    return model


def run(args, quiet=False):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 데이터 ----
    if args.graph_cache:
        dataset = CachedCIFData(args.data_root, args.graph_cache)
    else:
        dataset = CIFData(args.data_root)
    id_list = [dataset.id_prop_data[i][0] for i in range(len(dataset))]
    pos = {mid: i for i, mid in enumerate(id_list)}

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    idx = {k: [pos[m] for m in split[k]] for k in ("train", "val", "test")}
    groups = load_groups(args.group_file)

    loaders = {}
    for k in ("train", "val", "test"):
        loaders[k] = DataLoader(
            Subset(dataset, idx[k]),
            batch_size=args.batch_size,
            shuffle=(k == "train"),
            num_workers=args.num_workers,
            collate_fn=collate_pool,
            pin_memory=(device.type == "cuda"),
        )

    # ---- 학습 집합의 가중치 ----
    tr_ids = [id_list[i] for i in idx["train"]]
    tr_lab = np.array([float(dataset.id_prop_data[i][1])
                       for i in idx["train"]]).astype(int)
    gw_arr, tr_keys = group_weights(tr_ids, tr_lab, groups)
    gw_map = {mid: w for mid, w in zip(tr_ids, gw_arr)}

    n_strong = int((tr_lab == 1).sum())
    n_weak = int((tr_lab == 0).sum())
    total = n_strong + n_weak
    cw = torch.tensor([total / (2 * n_weak), total / (2 * n_strong)],
                      dtype=torch.float32, device=device)

    if not quiet:
        print(f"Device: {device}   Run: {args.run_name}   seed: {args.seed}")
        print(f"  train {len(idx['train'])} / val {len(idx['val'])} "
              f"/ test {len(idx['test'])}")
        print(f"  train units {len(set(tr_keys))}  "
              f"(weak {n_weak}, strong {n_strong})")
        print(f"  class weights [{cw[0]:.4f}, {cw[1]:.4f}]")
        print(f"  graph cache   {args.graph_cache or '사용 안 함 (매번 CIF 파싱)'}")
        n_par = sum(p.numel() for p in build(args, dataset, device).parameters()
                    if p.requires_grad)
        print(f"  trainable parameters {n_par:,}")

    model = build(args, dataset, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epochs)
    # [KO] reduction='none' 로 받아 직접 가중한다. CGCNN 원본은
    #      nn.NLLLoss() 를 그대로 평균내지만, 우리는 클래스 가중과
    #      그룹 가중을 곱해 가중 평균을 낸다.
    criterion = nn.NLLLoss(reduction="none")

    best_auc, best_state, patience = -1.0, None, 0
    history = {"train_loss": [], "val_auc": []}

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        num, den = 0.0, 0.0
        t0 = time.time()
        k_acc = int(getattr(args, "grad_accum", 1) or 1)   # instruction 35 follow-up: accumulation (1 = original loop)
        if k_acc == 1:
          for inputs, target, cif_ids in loaders["train"]:
            x = [inputs[0].to(device), inputs[1].to(device),
                 inputs[2].to(device), [c.to(device) for c in inputs[3]]]
            y = target.view(-1).long().to(device)
            out = model(*x)
            ell = criterion(out, y)                       # (B,)

            gw = torch.tensor([gw_map[c] for c in cif_ids],
                              dtype=torch.float32, device=device)
            w = cw[y] * gw                                # 클래스 x 그룹
            loss = (w * ell).sum() / w.sum()              # 가중 평균

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            num += float((w * ell).sum().item())
            den += float(w.sum().item())
        else:
          buf, n_mb = [], len(loaders["train"])
          for bi, mb in enumerate(loaders["train"]):
            buf.append(mb)
            if len(buf) < k_acc and bi < n_mb - 1:
                continue
            Wt = sum(float((cw[m[1].view(-1).long().to(device)] *
                            torch.tensor([gw_map[c] for c in m[2]], dtype=torch.float32, device=device)).sum())
                     for m in buf)                        # weight sum of the effective batch
            optimizer.zero_grad()
            for inputs, target, cif_ids in buf:
                x = [inputs[0].to(device), inputs[1].to(device),
                     inputs[2].to(device), [c.to(device) for c in inputs[3]]]
                y = target.view(-1).long().to(device)
                ell = criterion(model(*x), y)
                gw = torch.tensor([gw_map[c] for c in cif_ids], dtype=torch.float32, device=device)
                w = cw[y] * gw
                ((w * ell).sum() / Wt).backward()
                num += float((w * ell).sum().item())
                den += float(w.sum().item())
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step(); buf = []
        scheduler.step()
        train_loss = num / max(den, 1e-12)

        vm = evaluate(model, loaders["val"], device, groups)
        history["train_loss"].append(train_loss)
        history["val_auc"].append(vm["auc_material"])

        if not quiet:
            print(f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
                  f"val_auc={vm['auc_material']:.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"{time.time()-t0:.1f}s")

        if vm["auc_material"] > best_auc:
            best_auc = vm["auc_material"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                if not quiet:
                    print(f"Early stopping after epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    tm = evaluate(model, loaders["test"], device, groups)

    if not quiet:
        print(f"\nBest val AUC (material-level): {best_auc:.4f}")
        print(f"{'':13s}{'material':>10s}{'structure':>11s}")
        print(f"  Test AUC   {tm['auc_material']:10.4f}"
              f"{tm['auc_structure']:11.4f}")
        print(f"  Test Acc   {tm['accuracy_material']:10.4f}"
              f"{tm['accuracy_structure']:11.4f}")
        print(f"  Test F1    {tm['f1_weighted_material']:10.4f}"
              f"{tm['f1_weighted_structure']:11.4f}")
        print(f"  n          {tm['n_materials']:10d}{tm['n_structures']:11d}")
        print()
        print("  물질 단위 클래스별 / per class (material)")
        print(f"    {'':10s} {'precision':>10s} {'recall':>9s} {'F1':>9s} {'n':>6s}")
        for nm, ko in (("weak", "weak (0)"), ("strong", "strong (1)")):
            print(f"    {ko:10s} {tm[f'mat_precision_{nm}']:10.4f} "
                  f"{tm[f'mat_recall_{nm}']:9.4f} {tm[f'mat_f1_{nm}']:9.4f} "
                  f"{tm[f'mat_support_{nm}']:6d}")
        print(f"    {'macro F1':10s} {'':10s} {'':9s} "
              f"{tm['mat_f1_macro']:9.4f}")

    # ---- 저장 ----
    outdir = Path(args.result_dir) / args.run_name
    outdir.mkdir(parents=True, exist_ok=True)

    result = {
        "run_name": args.run_name,
        "model": "CGCNN",
        "seed": args.seed,
        "auc_material": round(tm["auc_material"], 4),
        "accuracy_material": round(tm["accuracy_material"], 4),
        "f1_weighted_material": round(tm["f1_weighted_material"], 4),
        "f1_macro_material": round(tm["mat_f1_macro"], 4),
        "n_materials": tm["n_materials"],
        "per_class_material": {
            c: {k: (round(tm[f"mat_{k}_{c}"], 4) if k != "support"
                    else tm[f"mat_support_{c}"])
                for k in ("precision", "recall", "f1", "support")}
            for c in ("weak", "strong")},
        "auc_structure": round(tm["auc_structure"], 4),
        "accuracy_structure": round(tm["accuracy_structure"], 4),
        "f1_weighted_structure": round(tm["f1_weighted_structure"], 4),
        "n_structures": tm["n_structures"],
        "n_params": int(n_params),
        "best_val_auc_material": round(best_auc, 4),
        "hyperparameters": {
            "atom_fea_len": args.atom_fea_len, "n_conv": args.n_conv,
            "h_fea_len": args.h_fea_len, "n_h": args.n_h,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs, "patience": args.patience, "grad_accum": int(getattr(args, "grad_accum", 1) or 1)},
    }
    (outdir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    # cv5_new copy: keep the selected (best val) weights; training and evaluation are unchanged.
    if best_state is not None:
        torch.save(best_state, outdir / "best.pt")

    import csv as _csv
    with open(outdir / "test_predictions.csv", "w", newline="",
              encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["mof_id", "group_id", "y_true", "y_pred_proba"])
        for i, mid in enumerate(tm["_ids"]):
            w.writerow([mid, groups.get(mid, mid),
                        int(tm["_labels"][i]), f"{tm['_probs'][i]:.10g}"])

    if not quiet:
        print(f"결과 저장: {outdir}/results.json")
    return best_auc, result


def get_parser():
    p = argparse.ArgumentParser(
        description="Train stock CGCNN under the MEFNet protocol",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=42,
                   help="가중치 초기화, 셔플, dropout 을 결정한다")
    # 데이터
    p.add_argument("--data_root", default="data/cgcnn_root")
    p.add_argument("--split_file",
                   default="../2_MEFNet_training/data/splits/split.json")
    p.add_argument("--group_file",
                   default="../2_MEFNet_training/data/splits/split_assignment.csv")
    p.add_argument("--result_dir", default="results")
    p.add_argument("--graph_cache", default=None,
                   help="cache_graphs.py 가 만든 캐시 폴더.\n"
                        "주면 CIF 를 다시 파싱하지 않아 크게 빨라진다.\n"
                        "path to the pre-computed neighbour lists")
    # CGCNN 아키텍처 (원본 인자 그대로)
    p.add_argument("--atom_fea_len", type=int, default=64)
    p.add_argument("--n_conv", type=int, default=3)
    p.add_argument("--h_fea_len", type=int, default=128)
    p.add_argument("--n_h", type=int, default=1)
    # 학습
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=1, help="instruction 35 follow-up: micro batches per step (micro = --batch_size)")
    return p


if __name__ == "__main__":
    sys.exit(0 if run(get_parser().parse_args())[0] > -1 else 1)
