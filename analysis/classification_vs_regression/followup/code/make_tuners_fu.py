#!/usr/bin/env python3
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""Instruction 35 follow-up tuner copies (asserted exact replacements; instr35/code files are not modified):
 cgcnn_tune_cls_fu.py <- instr35/code/cgcnn_tune_cls.py: training from followup/code/train_cgcnn_cls.py (package copy +
   --grad_accum); OOM -> same trial again as batch/2 x 2, then batch/4 x 4 (effective batch kept); still OOM -> FAIL and
   refilled (never 0.0); --lr_range / --wd_range (R28); all_trials.csv with state and grad_accum; accumulation counts.
 tune_cls_fold_r28.py <- instr35/code/tune_cls_fold.py: only --lr_range / --wd_range (R28) added."""
from pathlib import Path
H = legacy('revision/stageB_final_gcca/instr35'); F = legacy('revision/stageB_final_gcca/instr35/followup/code')
def make(src, dst, reps, head):
    s = (H / 'code' / src).read_text()
    for a, b in reps:
        assert s.count(a) == 1, (src, a[:70]); s = s.replace(a, b)
    (F / dst).write_text(head + s); print('wrote', dst)

make('cgcnn_tune_cls.py', 'cgcnn_tune_cls_fu.py', [
 ('sys.path.insert(1, str(legacy(\'revision/stageB_final_gcca/instr35/followup/code\')))\nimport oom_common as OC',
  'sys.path.insert(1, %r)\nsys.path.insert(0, str(legacy(\'revision/stageB_final_gcca/instr35/followup/code\')))\nimport oom_common as OC' % str(H / 'code')),
 ('from train_cgcnn import run, get_parser', 'from train_cgcnn_cls import run, get_parser   # follow-up: package copy + --grad_accum'),
 ('''        try:
            best_auc, res = run(a, quiet=True)
        except Exception as exc:
            if OC.is_oom(exc):                             # instruction 35: OOM -> FAIL, refilled
                print(f"  Trial {trial.number} OOM -> FAIL: {exc}", flush=True)
                import gc, torch; gc.collect(); torch.cuda.empty_cache()
                OC.record(args.output, trial.number, chosen, exc)
                raise OC.OOMTrial(str(exc))
            print(f"  Trial {trial.number} failed: {exc}")
            OC.record_error(args.output, trial.number, chosen, exc)
            return 0.0
        trials_log.append({"trial": trial.number,
                           "val_auc": best_auc, **chosen})''',
  '''        import gc, torch
        bs0 = a.batch_size; best_auc = None; last = None; k_used = 1
        for k_acc in (1, 2, 4):                            # follow-up: OOM -> B/2 x 2 -> B/4 x 4 (effective batch kept)
            if k_acc > 1:
                if bs0 % k_acc:
                    break
                gc.collect(); torch.cuda.empty_cache()
                print(f"  Trial {trial.number} OOM -> retry {bs0 // k_acc} x {k_acc} accumulation", flush=True)
                a.batch_size = bs0 // k_acc; a.grad_accum = k_acc; k_used = k_acc
                trial.set_user_attr('grad_accum', k_acc); trial.set_user_attr('micro_batch', a.batch_size)
                OC.record_accum(args.output, trial.number, chosen, k_acc)
            err = None
            try:
                best_auc, res = run(a, quiet=True)
            except Exception as exc:
                err = RuntimeError(f'{type(exc).__name__}: {exc}')   # text copy only: frames / GPU tensors of the failed try are released
            if err is None:
                break
            if not OC.is_oom(err):
                print(f"  Trial {trial.number} failed: {err}")
                OC.record_error(args.output, trial.number, chosen, err)
                return 0.0                                 # non-OOM error: original behaviour (logged)
            last = err; del err
        if best_auc is None:                               # still OOM at B/4 x 4 -> FAIL, refilled (not 0.0)
            print(f"  Trial {trial.number} OOM -> FAIL: {last}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
            OC.record(args.output, trial.number, chosen, last)
            raise OC.OOMTrial(str(last))
        trials_log.append({"trial": trial.number,
                           "val_auc": best_auc, **chosen, "grad_accum": k_used})'''),
 ('''    args = p.parse_args()
''', '''    p.add_argument("--lr_range", type=float, nargs=2, default=None, help="R28: widened lr range")
    p.add_argument("--wd_range", type=float, nargs=2, default=None, help="R28: widened weight_decay range")
    args = p.parse_args()
    if args.lr_range:
        SEARCH_SPACE["lr"] = ("float", *args.lr_range)
    if args.wd_range:
        SEARCH_SPACE["weight_decay"] = ("float", *args.wd_range)
'''),
 ('''        "n_fail": sum(t.state.name == "FAIL" for t in study.trials),''',
  '''        "n_fail": sum(t.state.name == "FAIL" for t in study.trials),
        "n_grad_accum": sum(t.user_attrs.get("grad_accum", 1) > 1 and t.state.name == "COMPLETE" for t in study.trials),
        "best_grad_accum": best.user_attrs.get("grad_accum", 1),
        "search_ranges": {"lr": SEARCH_SPACE["lr"][1:], "weight_decay": SEARCH_SPACE["weight_decay"][1:]},'''),
], '# [Instruction 35 follow-up copy, made by followup/code/make_tuners_fu.py]\n')

make('tune_cls_fold.py', 'tune_cls_fold_r28.py', [
 ("    parser.add_argument('--seed', type=int, default=42)\n",
  "    parser.add_argument('--seed', type=int, default=42)\n"
  "    parser.add_argument('--lr_range', type=float, nargs=2, default=None, help='R28: widened lr range')\n"
  "    parser.add_argument('--wd_range', type=float, nargs=2, default=None, help='R28: widened weight_decay range')\n"),
 ("sys.path.insert(0, str(legacy('revision/stageB_final_gcca/instr35/followup/code')))\nimport oom_common as OC",
  "sys.path.insert(0, %r)   # follow-up: instr35/code (oom_common)\nimport oom_common as OC" % str(H / 'code')),
 ("    args = parser.parse_args()\n",
  "    args = parser.parse_args()\n"
  "    if args.lr_range:\n        SEARCH_SPACE['lr'] = (('float', *args.lr_range), None)\n"
  "    if args.wd_range:\n        SEARCH_SPACE['weight_decay'] = (('float', *args.wd_range), None)\n"),
 ("        'seed':       args.seed,\n",
  "        'seed':       args.seed,\n        'search_ranges': {'lr': SEARCH_SPACE['lr'][0][1:], 'weight_decay': SEARCH_SPACE['weight_decay'][0][1:]},\n"),
], '# [Instruction 35 follow-up copy, made by followup/code/make_tuners_fu.py: --lr_range/--wd_range only]\n')
