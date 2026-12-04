#!/usr/bin/env python3
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""Instruction 35: builds train_cls.py = revision/code/train.py (classification) + --grad_accum K only (OOM retry of a final
run, user decision 2026-12-01 item 3), ported from stageB/code/train_reg_B.py: K consecutive micro-batches = one optimiser
step; the class x group weighted CE is normalised by the weight sum of the effective batch, the patch loss by the share of
samples with accessible patches. K = 1 is the original loop. Replacements asserted to match once; the original is read only."""
from pathlib import Path
s = (legacy('revision/code/train.py')).read_text()
R = [
('"""Train and evaluate MEFNet (CMoNet) for binary classification and save results.',
 '"""[Instruction 35 copy of revision/code/train.py: + --grad_accum K (gradient accumulation after CUDA OOM; params_json key\n'
 '\'grad_accum\'); K = 1 is the original loop. Imports configs/data/models of revision/code. Nothing else changed.]\n'
 'Original docstring:\nTrain and evaluate MEFNet (CMoNet) for binary classification and save results.'),
('''def compute_losses(model, batch, criterion_cls, config, device, group_weight=None,
                   class_weight=None):''', '''def compute_losses(model, batch, criterion_cls, config, device, group_weight=None,
                   class_weight=None, w_total=None, aux_share=None):'''),
('''    cls_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-12)
    if config.use_grid:
        aux = patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                             batch['patch_mask'].to(device))
''', '''    cls_loss = (per_sample * w).sum() / (w.sum().clamp_min(1e-12) if w_total is None else max(w_total, 1e-12))
    if config.use_grid:
        aux = patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                             batch['patch_mask'].to(device))
        if aux_share is not None:
            aux = aux * aux_share
'''),
('''    parser.add_argument('--params_json', type=str, default=None)
''', '''    parser.add_argument('--params_json', type=str, default=None)
    parser.add_argument('--grad_accum', type=int, default=1, help='instruction 35: gradient accumulation steps')
'''),
('''        print(f'[params_json] applied {_p["best_params"]}')
''', '''        print(f'[params_json] applied {_p["best_params"]}')
        if 'grad_accum' in _p:                       # instruction 35: set by oom_accum_retry_cls.py
            args.grad_accum = int(_p['grad_accum']); print(f'[params_json] grad_accum {args.grad_accum}')
'''),
('''        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                loss, loss_dict = compute_losses(model, batch, criterion_cls, config, device,
                                                 group_weight=group_weight,
                                                 class_weight=class_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1
            for k in meter:
                meter[k] += loss_dict[k]
''', '''        K = int(args.grad_accum)
        if K == 1:
          for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                loss, loss_dict = compute_losses(model, batch, criterion_cls, config, device,
                                                 group_weight=group_weight,
                                                 class_weight=class_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1
            for k in meter:
                meter[k] += loss_dict[k]
        else:                                            # instruction 35: K consecutive micro-batches = one step
          buf = []; cwc = class_weight.detach().cpu()
          for bi, mb in enumerate(train_loader):
            buf.append(mb)
            if len(buf) < K and bi < len(train_loader) - 1:
                continue
            Ws, Ns = [], []
            for b in buf:
                wb = cwc[b['label']]
                if group_weight is not None:
                    wb = wb * torch.as_tensor([group_weight.get((int(g), int(l)), 1.0) for g, l in
                                               zip(b['group_id'].cpu().numpy(), b['label'].cpu().numpy())], dtype=wb.dtype)
                Ws.append(float(wb.sum()))
                Ns.append(int((b['patch_mask'].sum(dim=1) > 0).sum()) if config.use_grid else 0)
            optimizer.zero_grad(set_to_none=True); step_loss = 0.0
            for j, b in enumerate(buf):
                with autocast(enabled=scaler.is_enabled()):
                    loss, loss_dict = compute_losses(model, b, criterion_cls, config, device, group_weight=group_weight,
                                                     class_weight=class_weight, w_total=sum(Ws),
                                                     aux_share=(Ns[j] / sum(Ns) if sum(Ns) else 0.0))
                scaler.scale(loss).backward(); step_loss += float(loss.item())
                for k in meter:
                    meter[k] += loss_dict[k] / len(buf)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += step_loss
            n_batches += 1
            buf = []
'''),
]
for a, b in R:
    assert s.count(a) == 1, a[:90]
    s = s.replace(a, b)
# imports of configs/data/models from revision/code
first_import = 'import os\n'
assert s.count(first_import) >= 1
s = s.replace(first_import, 'import os\nimport sys\nsys.path.insert(0, str(legacy(\'revision/code\')))\n', 1)
Path(__file__).with_name('train_cls.py').write_text(s); print('ok')
