#!/usr/bin/env python3
"""MOFormer benchmark: regression of log10 K_H.

Tokenizer, split files, pretrained backbone, seed, optimizer (Adam; backbone learning rate = lr x backbone_lr_mult),
weight decay, cosine schedule, gradient clipping, epochs, patience and hyperparameters are those of
benchmarks/models/moformer/train_moformer.py (imported, not modified). Regression as in the original MOFormer
repository (zcao0420/MOFormer, finetune_transformer.py): TransformerRegressor, MSE on the standardized target, weighted
by 1/n per (duplicate group, class) unit. Epoch selection and early stopping on the material-level validation ROC-AUC.
Output: test_predictions.csv, results.json, history.json.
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
from torch.utils.data import DataLoader

sys.path.insert(0, str((ROOT / 'benchmarks/models/moformer')))
sys.path.insert(0, str(_P(__file__).resolve().parent))
import train_moformer as T                                  # noqa: E402  (MOFormer trainer, unchanged)
from model.transformer import Transformer, TransformerRegressor   # noqa: E402  (original MOFormer repository)
from regression_common import load_target, group_weights, evaluate_frame   # noqa: E402


@torch.no_grad()
def predict(model, loader, device, mu, sd):
    """Predicted log10 K_H (de-standardized) of every structure of a loader."""
    model.eval(); ids, lab, pred = [], [], []
    for x, y, cid in loader:
        pred.append((model(x.to(device)).view(-1) * sd + mu).cpu().numpy()); lab.append(y.numpy()); ids += list(cid)
    return ids, np.concatenate(lab).astype(int), np.concatenate(pred)


def main():
    """Fine-tune MOFormer on log10 K_H and evaluate it on the test set."""
    p = argparse.ArgumentParser()
    for k in ('run_name', 'data_dir', 'group_file', 'result_dir', 'vocab_path', 'pretrained'):
        p.add_argument(f'--{k}', required=True)
    p.add_argument('--seed', type=int, default=42)
    for k, v in (('ntoken', 4021), ('d_model', 512), ('nhead', 8), ('d_hid', 512), ('nlayers', 6), ('batch_size', 32),
                 ('max_epochs', 50), ('patience', 10), ('num_workers', 2)):
        p.add_argument(f'--{k}', type=int, default=v)
    for k, v in (('lr', 1e-4), ('weight_decay', 1e-2), ('backbone_lr_mult', 0.2), ('dropout', 0.1), ('grad_clip', 1.0)):
        p.add_argument(f'--{k}', type=float, default=v)
    a = p.parse_args()
    T.set_seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok = T.MOFTokenizerLite(a.vocab_path, max_length=512)
    D = {k: T.MOFidDataset(Path(a.data_dir) / f'{k}.csv', Path(a.data_dir) / 'id_map.csv', k, tok) for k in ('train', 'val', 'test')}
    L = {k: DataLoader(D[k], batch_size=a.batch_size, shuffle=(k == 'train'), num_workers=a.num_workers,
                       collate_fn=T.collate, pin_memory=(device.type == 'cuda')) for k in D}
    groups = T.load_groups(a.group_file); TG = load_target(ROOT / 'data/target.csv')
    for k in D:
        bad = [i for i, l in zip(D[k].ids, D[k].label) if (TG[i] > -3) != bool(l)]
        assert not bad, f'{k}: label / log10 K_H disagree {bad[:5]}'
    gw = group_weights(D['train'].ids, D['train'].label, groups)
    ytr = np.array([TG[i] for i in D['train'].ids]); mu, sd = float(ytr.mean()), float(ytr.std())
    backbone = T.Transformer(ntoken=a.ntoken, d_model=a.d_model, nhead=a.nhead, d_hid=a.d_hid, nlayers=a.nlayers, dropout=a.dropout)
    T.load_pretrained(backbone, a.pretrained)
    model = TransformerRegressor(transformer=backbone, d_model=a.d_model).to(device)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    print(f'Device: {device}  Run: {a.run_name}  seed {a.seed}  train {len(D["train"])} / val {len(D["val"])} / '
          f'test {len(D["test"])}  target mean {mu:.4f} sd {sd:.4f}  params {n_params:,}', flush=True)
    opt = torch.optim.Adam([{'params': list(model.transformer.parameters()), 'lr': a.lr * a.backbone_lr_mult},
                            {'params': list(model.regressionHead.parameters()), 'lr': a.lr}], weight_decay=a.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.max_epochs)
    crit = nn.MSELoss(reduction='none')
    best, best_state, pat, hist = -1.0, None, 0, {'train_loss': [], 'val_auc': [], 'val_mae': []}
    for ep in range(1, a.max_epochs + 1):
        model.train(); num = den = 0.0; t0 = time.time()
        for x, _, cid in L['train']:
            y = torch.tensor([(TG[i] - mu) / sd for i in cid], dtype=torch.float32, device=device)
            w = torch.tensor([gw[i] for i in cid], dtype=torch.float32, device=device)
            ell = crit(model(x.to(device)).view(-1), y); loss = (w * ell).sum() / w.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip); opt.step()
            num += float((w * ell).sum()); den += float(w.sum())
        sch.step()
        vm, _ = evaluate_frame(*predict(model, L['val'], device, mu, sd), groups, TG)
        hist['train_loss'].append(num / max(den, 1e-12)); hist['val_auc'].append(vm['auc_material']); hist['val_mae'].append(vm['mae_material'])
        print(f"Epoch {ep:03d} | loss={hist['train_loss'][-1]:.4f} | val_auc={vm['auc_material']:.4f} | "
              f"val_mae={vm['mae_material']:.4f} | {time.time() - t0:.1f}s", flush=True)
        if vm['auc_material'] > best:
            best, pat = vm['auc_material'], 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= a.patience:
                print(f'Early stopping after epoch {ep}'); break
    model.load_state_dict(best_state)
    tm, d = evaluate_frame(*predict(model, L['test'], device, mu, sd), groups, TG)
    out = Path(a.result_dir) / a.run_name; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / 'test_predictions.csv', index=False)
    (out / 'results.json').write_text(json.dumps(dict(run_name=a.run_name, model='MOFormer regression', seed=a.seed,
        best_val_auc_material=best, target_mean=mu, target_sd=sd, n_params=n_params, args=vars(a),
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in tm.items()}), indent=2))
    (out / 'history.json').write_text(json.dumps(hist))
    print(f'Best val ROC-AUC (material) {best:.4f}; test material AUC {tm["auc_material"]:.4f} MAE {tm["mae_material"]:.4f}')


if __name__ == '__main__':
    main()
