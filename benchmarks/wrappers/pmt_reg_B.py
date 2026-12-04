#!/usr/bin/env python3
"""[Instruction 24 (stage B) copy of stageA_regression/code/pmt_reg_A.py: v3 labels (stageB/data/labels_v3.csv) and
v3 targets (stageB/data/target_v3.csv); disk log under stageB; nothing else changed.]"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""Instruction 14, stage A: PMTransformer (moftransformer 2.2.0) log10 K_H regression.
Training entry point, pretrained checkpoint, seed, Trainer arguments, DDP, epochs, batch sizes, lr and weight decay are
those of the R05 classification runs (revision/code/pmt/train_pmt.py: run_material_auc, MaterialAUCCallback with
ModelCheckpoint(monitor='val/material_auc', mode='max'); imported, not modified).
Regression = moftransformer's own regression task (loss_names {'regression': 1}):
  * heads.RegressionHead (Linear(hid, 1)) on the cls token; objectives.compute_regression: MSE on the target
    normalised with config mean / std (set to the train-split mean / std of log10 K_H)
Aligned with the other stage A models: per-structure group weight 1/n of its (group_id, label) unit (no class weight),
weighted mean of the per-sample MSE (compute_regression patched for that only; logging unchanged); checkpoint =
best val ROC-AUC at material level with the decoded prediction as score (the R05 callback, fed with the prediction).
Data: <root>/{train,val,test} = symlinks to the classification PMT folders; <root>/{split}_log10kh.json = targets.
Usage: pmt_reg_A.py train ...   then   pmt_reg_A.py predict ... (writes test_predictions.csv, results.json).
Instruction 16 (disk): pmt_reg_A.py slim ... [--verify] after predict: saves {'state_dict': best.ckpt state_dict} as
<result_dir>/<run>/best_weights.ckpt (state_dict only; moftransformer needs the .ckpt suffix) + target_norm.json,
then deletes every *.ckpt in the run's log dir (best.ckpt, last.ckpt, epoch=*.ckpt; ~1 GB each).
--verify (first run only): re-predicts the test set from best_weights.ckpt (same test_only loading path as best.ckpt)
and compares with test_predictions.csv; max |diff| > 1e-4 -> nothing deleted, PMT_VERIFY_FAIL + queue STOP written.
Each slim appends the free disk space to stageA_regression/pmt_disk_log.tsv; < 10 GB -> queue STOP (instruction 15)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REV = legacy('revision')
sys.path.insert(0, str(REV / 'code/pmt'))
sys.path.insert(0, str(legacy('revision/stageB/code')))
import train_pmt as T                                          # noqa: E402  (R05 trainer, unchanged)
from moftransformer.modules import objectives                  # noqa: E402
from moftransformer.modules.module_utils import Normalizer     # noqa: E402
from torchmetrics.functional import mean_absolute_error        # noqa: E402
from regA_common import load_target, group_weights, evaluate_frame   # noqa: E402

LABELS = legacy('revision/stageB/data/labels_v3.csv')   # stage B: v3 labels


def labels():
    d = pd.read_csv(LABELS); return dict(zip(d.iloc[:, 0], d.iloc[:, 1].astype(int)))


def make_patched_regression(gw, lab):
    def compute_regression(pl_module, batch, normalizer):
        infer = pl_module.infer(batch)
        logits = pl_module.regression_head(infer["cls_feats"]).squeeze(-1)
        labels_ = normalizer.encode(torch.FloatTensor(batch["target"]).to(logits.device))
        cif_ids = infer["cif_id"]
        w = torch.tensor([gw.get(c, 1.0) for c in cif_ids], dtype=torch.float32, device=logits.device)
        ell = F.mse_loss(logits.float(), labels_.float(), reduction="none")
        loss = (w * ell).sum() / w.sum()
        labels_ = labels_.to(torch.float32); logits = logits.to(torch.float32)
        ret = {"cif_id": cif_ids, "cls_feats": infer["cls_feats"], "regression_loss": loss,
               "regression_logits": normalizer.decode(logits), "regression_labels": normalizer.decode(labels_)}
        tr = getattr(pl_module, "trainer", None)
        if not pl_module.training and tr is not None and tr.validating:
            T.VAL_BUF["ids"] += list(cif_ids)
            T.VAL_BUF["prob"] += ret["regression_logits"].detach().float().cpu().tolist()   # score = prediction
            T.VAL_BUF["y"] += [lab[c] for c in cif_ids]
        phase = "train" if pl_module.training else "val"
        _l = getattr(pl_module, f"{phase}_regression_loss")(ret["regression_loss"])
        _m = getattr(pl_module, f"{phase}_regression_mae")(mean_absolute_error(ret["regression_logits"], ret["regression_labels"]))
        if pl_module.write_log:
            pl_module.log(f"regression/{phase}/loss", _l, sync_dist=True)
            pl_module.log(f"regression/{phase}/mae", _m, sync_dist=True)
        return ret
    return compute_regression


def make_root(src, dst):
    """dst/{split} -> src/{split} symlinks, dst/{split}_log10kh.json from fig1 targets; returns train mean, sd."""
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True); TG = load_target(legacy('revision/stageB/data/target_v3.csv')); lab = labels()
    for s in ('train', 'val', 'test'):
        if not (dst / s).exists():
            (dst / s).symlink_to(Path(src) / s)
        c = json.loads((Path(src) / f'{s}_hydrophobicity.json').read_text())
        assert all(lab[k] == int(v) for k, v in c.items())
        (dst / f'{s}_log10kh.json').write_text(json.dumps({k: float(TG[k]) for k in c}))
    y = np.array(list(json.loads((dst / 'train_log10kh.json').read_text()).values()))
    return float(y.mean()), float(y.std())


def train(a):
    mu, sd = make_root(a.src_dataset, a.root_dataset); lab = labels()
    groups = T.load_groups(a.group_file)
    tr = json.loads((Path(a.root_dataset) / 'train_log10kh.json').read_text())
    gw = group_weights(list(tr), [lab[k] for k in tr], groups)
    print(f'Run {a.run_name} seed {a.seed}  train {len(tr)}  target mean {mu:.4f} sd {sd:.4f}', flush=True)
    objectives.compute_regression = make_patched_regression(gw, lab)
    log_dir = Path(a.log_dir) / a.run_name; log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'target_norm.json').write_text(json.dumps(dict(mean=mu, std=sd)))
    devices = a.devices if a.devices == 'auto' else int(a.devices)
    T.run_material_auc(root_dataset=str(a.root_dataset), downstream='log10kh', log_dir=str(log_dir), groups=groups,
                       epoch_csv=str(log_dir / 'val_epochs.csv'), load_path=a.load_path, max_epochs=a.max_epochs,
                       batch_size=a.batch_size, per_gpu_batchsize=a.per_gpu_batchsize, learning_rate=a.learning_rate,
                       weight_decay=a.weight_decay, num_workers=a.num_workers, devices=devices, seed=a.seed,
                       test_only=False, loss_names={"classification": 0, "regression": 1}, n_targets=1,
                       mean=mu, std=sd, exp_name=a.run_name)


def predict(a):
    ids, pred, out, ck, nrm = test_predict(a)
    lab = labels(); groups = T.load_groups(a.group_file); TG = load_target(legacy('revision/stageB/data/target_v3.csv'))
    test = json.loads((Path(a.root_dataset) / 'test_log10kh.json').read_text())
    assert sorted(ids) == sorted(test), 'test ids differ from the test json'
    tm, d = evaluate_frame(ids, [lab[i] for i in ids], pred, groups, TG)
    d.to_csv(out / 'test_predictions.csv', index=False)
    log_dir = Path(a.log_dir) / a.run_name
    ve = pd.read_csv(log_dir / 'val_epochs.csv'); ve = ve[~ve.sanity]
    (out / 'results.json').write_text(json.dumps(dict(run_name=a.run_name, model='PMTransformer regression', seed=a.seed,
        checkpoint=str(ck), best_val_auc_material=float(ve.material_auc.max()), target_mean=nrm['mean'], target_sd=nrm['std'],
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in tm.items()}), indent=2))
    ve.to_csv(out / 'val_epochs.csv', index=False)
    print(f'test material AUC {tm["auc_material"]:.4f} MAE {tm["mae_material"]:.4f}  ({len(ids)} structures)')


def slim(a):
    import shutil, time
    A = legacy('revision/stageB'); Q = A / 'queue_logs_final'   # stage B queue
    log_dir = Path(a.log_dir) / a.run_name; out = Path(a.result_dir) / a.run_name
    ck = sorted(log_dir.rglob('best.ckpt')); assert len(ck) == 1, ck
    w = out / 'best_weights.ckpt'          # only {'state_dict'}; moftransformer accepts *.ckpt load paths only
    torch.save({'state_dict': torch.load(ck[0], map_location='cpu')['state_dict']}, w)
    shutil.copy(log_dir / 'target_norm.json', out / 'target_norm.json')
    note = dict(run=a.run_name, best_ckpt=str(ck[0]), weights=str(w), weights_bytes=w.stat().st_size)
    if a.verify:
        ids, pred, *_ = test_predict(a, load_path=w)
        ref = pd.read_csv(out / 'test_predictions.csv').set_index('mof_id').log10_KH_pred
        diff = float(np.max(np.abs(np.array(pred) - ref.loc[ids].values)))
        note.update(verify_n=len(ids), verify_max_abs_diff=diff, verify_ok=diff <= 1e-4)
        (out / 'weights_verify.json').write_text(json.dumps(note, indent=2)); print('verify', note, flush=True)
        if diff > 1e-4:
            (A / 'PMT_VERIFY_FAIL').write_text(json.dumps(note, indent=2)); (Q / 'STOP').write_text('PMT_VERIFY_FAIL\n')
            print('weights re-prediction differs: nothing deleted, queue STOP written'); return
    gone = [str(c) for c in log_dir.rglob('*.ckpt')]
    for c in gone:
        Path(c).unlink()
    free = shutil.disk_usage(A).free / 2 ** 30
    note.update(deleted=gone, free_gb_after=round(free, 2)); (out / 'slim.json').write_text(json.dumps(note, indent=2))
    new = not (A / 'pmt_disk_log.tsv').exists()
    with open(A / 'pmt_disk_log.tsv', 'a') as f:
        if new:
            f.write('time\trun\tweights_MB\tdeleted_ckpts\tfree_GB\n')
        f.write(f"{time.strftime('%F %T')}\t{a.run_name}\t{w.stat().st_size / 2 ** 20:.1f}\t{len(gone)}\t{free:.2f}\n")
    if free < 10:
        (Q / 'STOP').write_text(f"{time.strftime('%F %T')} LOWDISK {free:.1f} GB after {a.run_name}\n")
    print(f'slim {a.run_name}: weights {w.stat().st_size / 2 ** 20:.1f} MB, deleted {len(gone)} ckpt, free {free:.1f} GB')


def test_predict(a, load_path=None):
    import copy
    import pytorch_lightning as pl
    from moftransformer.config import config as _default_config
    from moftransformer.datamodules.datamodule import Datamodule
    from moftransformer.modules.module import Module
    from moftransformer.modules.module_utils import set_task
    from moftransformer.utils.validation import get_valid_config
    log_dir = Path(a.log_dir) / a.run_name
    if load_path is None:
        ck = sorted([c for c in log_dir.rglob('best.ckpt')])
        assert len(ck) == 1, ck
        ck = ck[0]
    else:
        ck = Path(load_path)
    nrm = json.loads((log_dir / 'target_norm.json').read_text())
    out = Path(a.result_dir) / a.run_name; out.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(_default_config())
    cfg.update({"root_dataset": str(a.root_dataset), "downstream": 'log10kh', "load_path": str(ck),
                "loss_names": {"classification": 0, "regression": 1}, "n_targets": 1, "mean": nrm['mean'], "std": nrm['std'],
                "num_workers": a.num_workers, "devices": 1, "num_nodes": 1, "test_only": True, "visualize": False,
                "split": "test", "log_dir": str(out), "seed": a.seed})
    cfg = get_valid_config(cfg)
    pl.seed_everything(a.seed)
    model = Module(cfg); model.eval(); dm = Datamodule(cfg); dm.setup('test'); set_task(model)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model = model.to(dev)
    norm = Normalizer(nrm['mean'], nrm['std'], dev)
    ids, pred = [], []
    with torch.no_grad():
        for b in dm.test_dataloader():
            b = {k: (v.to(dev) if torch.is_tensor(v) else [x.to(dev) for x in v] if isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]) else v)
                 for k, v in b.items()}
            inf = model.infer(b)
            pred += norm.decode(model.regression_head(inf['cls_feats']).squeeze(-1).float()).cpu().tolist(); ids += list(inf['cif_id'])
    return ids, pred, out, ck, nrm

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'predict', 'slim'])
    for k in ('run_name', 'root_dataset', 'group_file', 'log_dir', 'result_dir'):
        p.add_argument(f'--{k}', required=True)
    p.add_argument('--src_dataset'); p.add_argument('--load_path'); p.add_argument('--seed', type=int, default=22)
    for k, v in (('max_epochs', 20), ('batch_size', 32), ('per_gpu_batchsize', 8), ('num_workers', 8)):
        p.add_argument(f'--{k}', type=int, default=v)
    p.add_argument('--learning_rate', type=float, default=1e-4); p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--devices', default='auto'); p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    {'train': train, 'predict': predict, 'slim': slim}[a.mode](a)


if __name__ == '__main__':
    main()
