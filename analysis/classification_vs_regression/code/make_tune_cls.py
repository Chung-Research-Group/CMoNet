#!/usr/bin/env python3
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""Instruction 35: builds tune_cls_fold.py = revision/code/tune_mefnet_fold.py (classification, unchanged copy) + OOM handling
only (user decision 2026-12-01, item 3): OOM -> retry the trial with gradient accumulation (B -> B/2 x 2 -> B/4 x 4 -> B/8 x 8,
effective batch kept); still OOM -> the trial is FAIL (not 0.0) and a new trial is run until --n_complete COMPLETE trials.
Every replacement is asserted to match exactly once. The original file is read only."""
from pathlib import Path
src = legacy('revision/code/tune_mefnet_fold.py')
s = src.read_text()
R = []
R.append(('"""Optuna hyperparameter search for MEFNet classification (material-level val AUC).',
 '"""[Instruction 35 copy of revision/code/tune_mefnet_fold.py (classification). Added only: OOM -> gradient accumulation retry\n'
 'of the same trial (B/2 x 2, B/4 x 4, B/8 x 8; effective batch kept), still OOM -> trial FAIL (not 0.0); --n_complete N runs\n'
 'until N COMPLETE trials. With grad_accum 1 the training loop is the original one. Data paths from the command line.]\n'
 'Original docstring:\nOptuna hyperparameter search for MEFNet classification (material-level val AUC).'))
R.append(('import os\nimport gc\n', 'import os\nimport gc\nimport sys\nsys.path.insert(0, str(legacy(\'revision/code\')))\n'))
R.append(('from train import model_inputs\n', 'from train import model_inputs\nsys.path.insert(0, str(legacy(\'revision/stageB_final_gcca/instr35/code\')))\nimport oom_common as OC\nOC.MAX_OOM = 10 ** 9\n\n\ndef _chunks(loader, k):\n    buf = []\n    for b in loader:\n        buf.append(b)\n        if len(buf) == k:\n            yield buf; buf = []\n    if buf:\n        yield buf\n'))
old_loop = s[s.index('        for batch in train_loader:\n            optimizer.zero_grad(set_to_none=True)'):s.index('            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)')]
assert old_loop.count('total_loss.backward()') == 1
new_loop = '''        k_acc = int(getattr(config, 'grad_accum', 1))     # instruction 35: 1 = original loop
        for micro in _chunks(train_loader, k_acc):
            optimizer.zero_grad(set_to_none=True)
            if k_acc > 1:                                  # normalisers of the effective batch
                cwc = class_weight.detach().cpu(); W, N = [], []
                for b in micro:
                    wb = cwc[b['label']]
                    if group_weight is not None:
                        wb = wb * torch.as_tensor([group_weight.get((int(g), int(l)), 1.0) for g, l in
                                                   zip(b['group_id'].cpu().numpy(), b['label'].cpu().numpy())], dtype=wb.dtype)
                    W.append(float(wb.sum())); N.append(int((b['patch_mask'].sum(dim=1) > 0).sum()) if config.use_grid else 0)
                Wt, Nt = sum(W), sum(N)
            for j, batch in enumerate(micro):
                outputs = model(**model_inputs(batch, device), return_aux=True)

                labels          = batch['label'].to(device)
                per_sample      = criterion_cls(outputs['logits'], labels)
                w = class_weight[labels]
                if group_weight is not None:
                    gids = batch['group_id'].cpu().numpy()
                    labs = labels.cpu().numpy()
                    gw = torch.as_tensor(
                        [group_weight.get((int(g), int(l)), 1.0) for g, l in zip(gids, labs)],
                        dtype=per_sample.dtype, device=per_sample.device)
                    w = w * gw
                if k_acc == 1:
                    cls_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-12)
                else:
                    cls_loss = (per_sample * w).sum() / max(Wt, 1e-12)

                if config.use_grid:
                    patch_aux_loss = masked_patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                                                           batch['patch_mask'].to(device))
                    if k_acc != 1:
                        patch_aux_loss = patch_aux_loss * (N[j] / Nt if Nt else 0.0)
                else:
                    patch_aux_loss = torch.zeros((), device=device)

                total_loss = (config.cls_weight       * cls_loss +
                              config.patch_aux_weight * patch_aux_loss)

                total_loss.backward()
                del outputs, total_loss
'''
# check the original loop body is what we re-indent (weights, cls_loss, aux, total)
for frag in ("w = class_weight[labels]", "cls_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-12)",
             "masked_patch_aux_loss(outputs['patch_recon_pred']", "config.patch_aux_weight * patch_aux_loss"):
    assert frag in old_loop, frag
assert old_loop.count('\n') == 26, old_loop.count('\n')
R.append((old_loop, new_loop))
R.append(('''    try:
        val_auc = train_and_evaluate(config, device)
    except Exception as e:
        print(f"  Trial {trial.number} failed: {e}")
        return 0.0
''', '''    bs0 = config.batch_size; val_auc = None; last = None
    for k_acc in (1, 2, 4, 8):                             # instruction 35: OOM -> accumulation, effective batch kept
        if k_acc > 1:
            if bs0 % k_acc:
                break
            gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(f"  Trial {trial.number} OOM -> retry {bs0 // k_acc} x {k_acc} accumulation", flush=True)
            config.batch_size = bs0 // k_acc; config.grad_accum = k_acc
            trial.set_user_attr('grad_accum', k_acc); trial.set_user_attr('micro_batch', config.batch_size)
            OC.record_accum(args.output, trial.number, chosen, k_acc)
        err = None
        try:
            val_auc = train_and_evaluate(config, device)
        except Exception as e:
            err = e
        if err is None:
            break
        if not OC.is_oom(err):
            print(f"  Trial {trial.number} failed: {err}")
            OC.record_error(args.output, trial.number, chosen, err)
            return 0.0                                     # non-OOM error: original behaviour (logged)
        last = err; del err
    if val_auc is None:                                    # still OOM at the smallest micro batch -> FAIL, refilled
        print(f"  Trial {trial.number} OOM -> FAIL", flush=True)
        gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
        OC.record(args.output, trial.number, chosen, last)
        raise OC.OOMTrial('OOM')
'''))
R.append(('''def print_callback(study, trial):
''', '''def print_callback(study, trial):
    if trial.value is None:
        print(f"\\nTrial {trial.number:03d} FAIL ({trial.state.name})"); return
'''))
R.append(('''    parser.add_argument('--n_trials', type=int, default=100)
''', '''    parser.add_argument('--n_trials', type=int, default=100)
    parser.add_argument('--n_complete', type=int, default=100, help='instruction 35: run until this many COMPLETE trials')
'''))
R.append(('''    study.optimize(
        objective,
        n_trials=args.n_trials,
        callbacks=[print_callback],
    )
''', '''    class _StopAtN:                                         # instruction 35: stop at n COMPLETE trials (OOM FAIL refilled)
        def __call__(self, st, tr):
            if sum(t.state.name == 'COMPLETE' for t in st.trials) >= args.n_complete:
                st.stop()
    study.optimize(
        objective,
        n_trials=3 * args.n_complete + 20, catch=(OC.OOMTrial,),
        callbacks=[print_callback, _StopAtN()],
    )
'''))
R.append(('''    sorted_trials = sorted(
        study.trials,''', '''    sorted_trials = sorted(
        [t for t in study.trials if t.value is not None],'''))
R.append(('''        'n_trials':     args.n_trials,
''', '''        'n_trials':     args.n_trials,
        'n_complete':   sum(t.state.name == 'COMPLETE' for t in study.trials),
        'n_fail':       sum(t.state.name == 'FAIL' for t in study.trials),
        'n_grad_accum': sum(t.user_attrs.get('grad_accum', 1) > 1 and t.state.name == 'COMPLETE' for t in study.trials),
        'best_grad_accum': study.best_trial.user_attrs.get('grad_accum', 1),
'''))
R.append(('''        row = {'trial': t.number, 'val_auc': t.value}
''', '''        row = {'trial': t.number, 'val_auc': t.value, 'state': t.state.name, 'grad_accum': t.user_attrs.get('grad_accum', 1)}
'''))
for a, b in R:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
Path(__file__).with_name('tune_cls_fold.py').write_text(s)
print('ok')
