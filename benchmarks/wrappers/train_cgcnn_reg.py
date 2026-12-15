#!/usr/bin/env python3
"""CGCNN benchmark: regression of log10 K_H.

Data loading, graph cache, seed, Adam with a cosine schedule, gradient clipping, epochs, patience and the hyperparameter
interface are those of benchmarks/models/cgcnn/train_cgcnn.py (imported, not modified). Regression as in the original
CGCNN repository (txie-93/cgcnn, task regression): CrystalGraphConvNet(classification=False) with one linear output.
Loss: SmoothL1 (beta 1) on log10 K_H (default; --loss mse --target_norm train gives the original MSE on the
standardized target), weighted by 1/n per (duplicate group, class) unit. Epoch selection and early stopping on the
material-level validation ROC-AUC (score = predicted log10 K_H). get_parser() / run(a, quiet, save) are also used by
tune_cgcnn_reg.py (save=False writes nothing). Output: test_predictions.csv, results.json.
"""
import os as _os; from pathlib import Path as _P
ROOT = _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists()))  # repository root
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

CG = (ROOT / 'benchmarks/models/cgcnn')
sys.path.insert(0, str(CG))
sys.path.insert(0, str(_P(__file__).resolve().parent))
import train_cgcnn as T                                   # noqa: E402  (CGCNN trainer, unchanged)
from cgcnn.data import CIFData, collate_pool              # noqa: E402
from cgcnn.model import CrystalGraphConvNet               # noqa: E402
from regression_common import load_target, group_weights, evaluate_frame   # noqa: E402


@torch.no_grad()
def predict(model, loader, device, mu, sd):
    """Predicted log10 K_H (de-standardized) of every structure of a loader."""
    model.eval(); ids, lab, pred = [], [], []
    for inputs, target, cif_ids in loader:
        x = [inputs[0].to(device), inputs[1].to(device), inputs[2].to(device), [c.to(device) for c in inputs[3]]]
        pred.append((model(*x).view(-1) * sd + mu).cpu().numpy()); lab.append(target.view(-1).numpy()); ids += list(cif_ids)
    return ids, np.concatenate(lab).astype(int), np.concatenate(pred)


def get_parser():
    """Command-line options of the CGCNN regression run."""
    p = argparse.ArgumentParser()
    p.add_argument('--target_file', required=True)
    p.add_argument('--run_name', required=True); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_root', default='data/inputs/bench/cgcnn_root'); p.add_argument('--graph_cache', default=None)
    p.add_argument('--split_file', required=True); p.add_argument('--group_file', required=True)
    p.add_argument('--result_dir', required=True)
    for k, v in (('atom_fea_len', 64), ('n_conv', 3), ('h_fea_len', 128), ('n_h', 1), ('batch_size', 128),
                 ('max_epochs', 300), ('patience', 30), ('num_workers', 2)):
        p.add_argument(f'--{k}', type=int, default=v)
    for k, v in (('lr', 1e-3), ('weight_decay', 0.0), ('grad_clip', 1.0)):
        p.add_argument(f'--{k}', type=float, default=v)
    p.add_argument('--loss', choices=['smoothl1', 'mse'], default='smoothl1')
    p.add_argument('--target_norm', choices=['none', 'train'], default='none')
    p.add_argument('--grad_accum', type=int, default=1, help='gradient accumulation steps (micro batch = --batch_size)')
    return p


def run(a, quiet=False, save=True):
    """Train CGCNN on log10 K_H with the group weights and evaluate it on the test set."""
    T.set_seed(a.seed)
    log = (lambda *x, **k: None) if quiet else print
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = T.CachedCIFData(a.data_root, a.graph_cache) if a.graph_cache else CIFData(a.data_root)
    id_list = [ds.id_prop_data[i][0] for i in range(len(ds))]; pos = {m: i for i, m in enumerate(id_list)}
    lab_of = {ds.id_prop_data[i][0]: int(float(ds.id_prop_data[i][1])) for i in range(len(ds))}
    split = json.loads(Path(a.split_file).read_text()); idx = {k: [pos[m] for m in split[k]] for k in ('train', 'val', 'test')}
    groups = T.load_groups(a.group_file); TG = load_target(a.target_file)
    bad = [m for m in id_list if (TG[m] > -3) != bool(lab_of[m])]
    assert not bad, f'label / log10 K_H disagree: {bad[:5]}'
    L = {k: DataLoader(Subset(ds, idx[k]), batch_size=a.batch_size, shuffle=(k == 'train'), num_workers=a.num_workers,
                       collate_fn=collate_pool, pin_memory=(device.type == 'cuda')) for k in ('train', 'val', 'test')}
    tr_ids = [id_list[i] for i in idx['train']]
    gw = group_weights(tr_ids, [lab_of[m] for m in tr_ids], groups)
    ytr = np.array([TG[m] for m in tr_ids]); mu, sd = (float(ytr.mean()), float(ytr.std())) if a.target_norm == 'train' else (0.0, 1.0)
    s0 = ds[0][0]
    model = CrystalGraphConvNet(s0[0].shape[-1], s0[1].shape[-1], atom_fea_len=a.atom_fea_len, n_conv=a.n_conv,
                                h_fea_len=a.h_fea_len, n_h=a.n_h, classification=False).to(device)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    log(f'Device: {device}  Run: {a.run_name}  seed {a.seed}  train {len(idx["train"])} / val {len(idx["val"])} / '
          f'test {len(idx["test"])}  target mean {mu:.4f} sd {sd:.4f}  params {n_params:,}', flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.max_epochs)
    crit = nn.MSELoss(reduction='none') if a.loss == 'mse' else nn.SmoothL1Loss(reduction='none', beta=1.0)
    best, best_state, pat, hist = -1.0, None, 0, {'train_loss': [], 'val_auc': [], 'val_mae': []}
    for ep in range(1, a.max_epochs + 1):
        model.train(); num = den = 0.0; t0 = time.time()
        k_acc = int(getattr(a, 'grad_accum', 1) or 1)   # gradient accumulation (1 = original loop)
        buf = []
        for bi, mb in enumerate(L['train']):
            buf.append(mb)
            if len(buf) < k_acc and bi < len(L['train']) - 1:
                continue
            Wt = sum(float(sum(gw[c] for c in m[2])) for m in buf)
            opt.zero_grad()
            for inputs, _, cif_ids in buf:
                x = [inputs[0].to(device), inputs[1].to(device), inputs[2].to(device), [c.to(device) for c in inputs[3]]]
                y = torch.tensor([(TG[c] - mu) / sd for c in cif_ids], dtype=torch.float32, device=device)
                w = torch.tensor([gw[c] for c in cif_ids], dtype=torch.float32, device=device)
                ell = crit(model(*x).view(-1), y)
                loss = (w * ell).sum() / w.sum() if k_acc == 1 else (w * ell).sum() / Wt
                loss.backward()
                num += float((w * ell).sum()); den += float(w.sum())
            nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip); opt.step(); buf = []
        sch.step()
        vm, _ = evaluate_frame(*predict(model, L['val'], device, mu, sd), groups, TG)
        hist['train_loss'].append(num / max(den, 1e-12)); hist['val_auc'].append(vm['auc_material']); hist['val_mae'].append(vm['mae_material'])
        log(f"Epoch {ep:03d} | loss={hist['train_loss'][-1]:.4f} | val_auc={vm['auc_material']:.4f} | "
              f"val_mae={vm['mae_material']:.4f} | {time.time() - t0:.1f}s", flush=True)
        if vm['auc_material'] > best:
            best, pat = vm['auc_material'], 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= a.patience:
                log(f'Early stopping after epoch {ep}'); break
    model.load_state_dict(best_state)
    tm, d = evaluate_frame(*predict(model, L['test'], device, mu, sd), groups, TG)
    if not save:
        return best, tm
    out = Path(a.result_dir) / a.run_name; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / 'test_predictions.csv', index=False)
    (out / 'results.json').write_text(json.dumps(dict(run_name=a.run_name, model='CGCNN regression', seed=a.seed,
        best_val_auc_material=best, target_mean=mu, target_sd=sd, n_params=n_params, args=vars(a),
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in tm.items()}), indent=2))
    (out / 'history.json').write_text(json.dumps(hist))
    torch.save(best_state, out / 'best.pt')
    print(f'Best val ROC-AUC (material) {best:.4f}; test material AUC {tm["auc_material"]:.4f} MAE {tm["mae_material"]:.4f}')
    return best, tm


def main():
    """Run from the command line."""
    run(get_parser().parse_args())


if __name__ == '__main__':
    main()
