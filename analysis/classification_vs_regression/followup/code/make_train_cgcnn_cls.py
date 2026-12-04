#!/usr/bin/env python3
"""Instruction 35 follow-up: train_cgcnn_cls.py = MEFNet_package/code/5_benchmarks/cgcnn/train_cgcnn.py with only
(a) the package folder on sys.path (so cgcnn/ imports as before) and (b) --grad_accum K: K micro batches per optimizer
step, loss normalised by the class x group weight sum of the whole effective batch (K = 1 -> the original loop).
Exact asserted replacements; the package file is not modified."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
SRC = legacy('MEFNet_package/code/5_benchmarks/cgcnn/train_cgcnn.py')
s = SRC.read_text(encoding='utf-8')
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('from torch.utils.data import DataLoader, Subset\n',
    'from torch.utils.data import DataLoader, Subset\n'
    'sys.path.insert(0, %r)   # instruction 35 follow-up copy: package folder (cgcnn/)\n' % str(SRC.parent))
old = '''        for inputs, target, cif_ids in loaders["train"]:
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
'''
new = '''        k_acc = int(getattr(args, "grad_accum", 1) or 1)   # instruction 35 follow-up: accumulation (1 = original loop)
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
'''
rep(old, new)
rep('    p.add_argument("--num_workers", type=int, default=2)\n',
    '    p.add_argument("--num_workers", type=int, default=2)\n'
    '    p.add_argument("--grad_accum", type=int, default=1, help="instruction 35 follow-up: micro batches per step (micro = --batch_size)")\n')
rep('"max_epochs": args.max_epochs, "patience": args.patience},',
    '"max_epochs": args.max_epochs, "patience": args.patience, "grad_accum": int(getattr(args, "grad_accum", 1) or 1)},')
s = ('# [Instruction 35 follow-up copy of %s, made by make_train_cgcnn_cls.py: package path + --grad_accum only]\n' % SRC) + s
(legacy('revision/stageB_final_gcca/instr35/followup/code') / 'train_cgcnn_cls.py').write_text(s, encoding='utf-8'); print('ok')
