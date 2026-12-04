#!/usr/bin/env python3
"""Instruction 20 (stage B, R59-1): regression copy of MEFNet_package/code/5_benchmarks/cgcnn/tune_cgcnn_fold.py.
Changes: trials train with stageB/code/cgcnn_reg_B.run (CGCNN classification=False output, SmoothL1 beta 1 on raw
log10 K_H, group weights only - the stage A CGCNN setting of instruction 19) instead of train_cgcnn.run;
--target_file (v3 targets); trial runs write nothing (save=False). Search space, sampler, seeds, budget unchanged.
Objective = val ROC-AUC at material level with the predicted log10 K_H as score.
Original docstring:
Optuna hyperparameter search for the CGCNN benchmark (maximises validation material-level AUC).
cv5_nested copy of PI_package tune_cgcnn.py. Search space, sampler, objective and training (train_cgcnn.run) are unchanged;
split and class weights already follow --split_file. Added only: --storage (study DB, a new study each run) and the
Optuna version / data paths recorded in best_params.json."""

from __future__ import annotations

import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse
import json
import os
import sys
from pathlib import Path

import optuna

sys.path.insert(0, str(legacy('revision/stageB/code')))
from cgcnn_reg_B import run, get_parser
import oom_common as OC   # instruction 20 supplement 2


SEARCH_SPACE = {
    "lr":           ("float", 3e-5, 1e-3),
    "weight_decay": ("float", 1e-4, 1.0),
    "batch_size":   [32, 64, 128, 256],
    "atom_fea_len": [64, 128, 256],
    "n_conv":       [3, 4, 5],
    "h_fea_len":    [128, 256, 512],
    "n_h":          [1, 2, 3],
}


def make_args(base, trial):
    """Training arguments for one Optuna trial."""
    import copy
    a = copy.deepcopy(base)
    chosen = {}
    for name, spec in SEARCH_SPACE.items():
        if isinstance(spec, tuple) and spec[0] == "float":
            v = trial.suggest_float(name, spec[1], spec[2], log=True)
        else:
            v = trial.suggest_categorical(name, list(spec))
        setattr(a, name, v)
        chosen[name] = v
    return a, chosen


def main() -> int:
    p = argparse.ArgumentParser(
        description="Optuna tuning for CGCNN under the MEFNet protocol",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--output", default="results/tuning/tune_cgcnn")
    p.add_argument("--n_trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=42,
                   help="seed of the TPE sampler (separate from the training seed)")
    p.add_argument("--train_seed", type=int, default=42,
                   help="fixed training seed used during tuning")
    p.add_argument("--max_epochs", type=int, default=150,
                   help="tuning budget; shorter than the final training")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--data_root", default="data/benchmark/cgcnn_root")
    p.add_argument("--split_file",
                   default="data/splits/split.json")
    p.add_argument("--group_file",
                   default="data/splits/split_assignment.csv")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--graph_cache", default=None,
                   help="graph cache folder created by cache_graphs.py (strongly recommended)")
    p.add_argument("--target_file", required=True)
    p.add_argument("--resume", action="store_true", help="continue a stored study (after OOM10)")
    p.add_argument("--storage", required=True,
                   help="e.g. sqlite:////abs/path/study.db; must not hold this study yet")
    p.add_argument('--enqueue_file', default=None, help='instruction 24: JSON list of param dicts; only these are run (n_trials = len)')
    p.add_argument('--stop_after_oom', action='store_true', help='instruction 24: exit 76 after the first OOM (re-run probe)')
    p.add_argument('--accum_on_oom', action='store_true', help='instruction 25: OOM -> retry as batch/2 x 2 accumulation')
    p.add_argument('--n_complete', type=int, default=None, help='instruction 25: run until this many COMPLETE trials')
    p.add_argument('--lr_range', type=float, nargs=2, default=None, help='instruction 24 (R28): widened lr range')
    p.add_argument('--wd_range', type=float, nargs=2, default=None, help='instruction 24 (R28): widened weight_decay range')
    args = p.parse_args()

    if args.lr_range: SEARCH_SPACE['lr'] = ('float', *args.lr_range)
    if args.wd_range: SEARCH_SPACE['weight_decay'] = ('float', *args.wd_range)
    if args.enqueue_file or args.stop_after_oom or args.lr_range or args.wd_range or args.n_complete: OC.MAX_OOM = 10 ** 9   # re-run / R28: no OOM10 exit (one per GPU already)
    OC.STOP_AFTER_OOM = args.stop_after_oom
    os.makedirs(args.output, exist_ok=True)

    base = get_parser().parse_args([
        "--run_name", "_tune_tmp",
        "--data_root", args.data_root,
        "--split_file", args.split_file,
        "--group_file", args.group_file,
        "--seed", str(args.train_seed),
        "--max_epochs", str(args.max_epochs),
        "--patience", str(args.patience),
        "--num_workers", str(args.num_workers),
        "--result_dir", os.path.join(args.output, "_trials"),
        "--target_file", args.target_file,
    ] + (["--graph_cache", args.graph_cache] if args.graph_cache else []))

    n_comb = 1
    n_cont = 0
    for spec in SEARCH_SPACE.values():
        if isinstance(spec, tuple):
            n_cont += 1
        else:
            n_comb *= len(spec)

    print("=" * 62)
    print("CGCNN hyperparameter search  (MEFNet protocol)")
    print("=" * 62)
    print(f"searching {len(SEARCH_SPACE)} parameters")
    for k, spec in SEARCH_SPACE.items():
        if isinstance(spec, tuple):
            print(f"    {k:16s} [{spec[1]:.1e}, {spec[2]:.1e}]  continuous (log)")
        else:
            print(f"    {k:16s} {spec}")
    print(f"categorical combinations {n_comb:,}   continuous {n_cont}   trials {args.n_trials}")
    print(f"tuning budget max_epochs={args.max_epochs} patience={args.patience}")
    print(f"graph cache {args.graph_cache or 'not used (very slow)'}")
    print(f"num_workers {args.num_workers}")
    print("=" * 62)
    print()

    trials_log = []

    def objective(trial):
        a, chosen = make_args(base, trial)
        a.run_name = f"trial_{trial.number:03d}"
        try:
            bs0 = a.batch_size
            for k_acc in (1, 2, 4, 8):                     # instruction 25: 256 -> 128x2 -> 64x4 -> 32x8 (effective batch kept)
                if k_acc > 1:
                    if not args.accum_on_oom or bs0 % k_acc:
                        break
                    import gc, torch; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    print(f"  Trial {trial.number} OOM -> retry {bs0 // k_acc} x {k_acc} accumulation", flush=True)
                    a.batch_size = bs0 // k_acc; a.grad_accum = k_acc
                    trial.set_user_attr('grad_accum', k_acc); trial.set_user_attr('micro_batch', a.batch_size)
                oom_here = False
                try:
                    best_auc, res = run(a, quiet=True, save=False)
                except Exception as exc0:
                    if not OC.is_oom(exc0) or not args.accum_on_oom or k_acc == 8:
                        raise
                    oom_here = True
                if not oom_here:
                    break
        except Exception as exc:
            if OC.is_oom(exc):                             # instruction 20 supplement 2: OOM -> FAIL, not 0
                print(f"  Trial {trial.number} OOM -> FAIL: {exc}")
                import gc, torch; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
                OC.record(args.output, trial.number, chosen, exc)
                raise OC.OOMTrial(str(exc))
            print(f"  Trial {trial.number} failed: {exc}")
            return 0.0
        trials_log.append({"trial": trial.number,
                           "val_auc": best_auc, **chosen})
        print(f"Trial {trial.number:03d}  val_auc={best_auc:.4f}  "
              f"lr={chosen['lr']:.2e} wd={chosen['weight_decay']:.2e} "
              f"bs={chosen['batch_size']} afl={chosen['atom_fea_len']} "
              f"nc={chosen['n_conv']} h={chosen['h_fea_len']} nh={chosen['n_h']}")
        return best_auc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        study_name="cgcnn",
        storage=args.storage,
        load_if_exists=args.resume)
    n_run = OC.remaining(study, args.n_trials) if args.resume else args.n_trials

    stop_cb = []
    if args.n_complete:                                        # instruction 25: fill to n COMPLETE trials
        need = max(0, args.n_complete - sum(t.state.name == 'COMPLETE' for t in study.trials))
        def _stop(st, tr, _n=args.n_complete):
            if sum(t.state.name == 'COMPLETE' for t in st.trials) >= _n:
                st.stop()
        stop_cb = [_stop]; n_run = 3 * need + 20 if need else 0
    if args.enqueue_file:                                      # instruction 24: supplement-2 re-run of given settings
        _cfg = json.loads(open(args.enqueue_file).read())
        for _c in _cfg:
            study.enqueue_trial(_c)
        n_run = len(_cfg)
    print(f'trials to run: {n_run} (resume={args.resume}, stored {len(study.trials)})', flush=True)
    study.optimize(objective, n_trials=n_run, catch=(OC.OOMTrial,), callbacks=stop_cb)

    best = study.best_trial
    out = {
        "model": "CGCNN regression (SmoothL1, raw log10 K_H, group weights)",
        "best_val_auc": best.value,
        "best_trial": best.number,
        "best_params": best.params,
        "n_trials": args.n_trials,
        "n_complete": sum(t.state.name == "COMPLETE" for t in study.trials),   # instruction 25
        "n_fail": sum(t.state.name == "FAIL" for t in study.trials),
        "n_grad_accum": sum(t.user_attrs.get("grad_accum", 1) > 1 and t.state.name == "COMPLETE" for t in study.trials),
        "best_grad_accum": best.user_attrs.get("grad_accum", 1),
        "searched_params": list(SEARCH_SPACE.keys()),
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "seed": args.seed,
        "train_seed": args.train_seed,
        "optuna_version": optuna.__version__,
        "data": {k: getattr(args, k) for k in ("data_root", "split_file", "group_file", "graph_cache", "storage", "target_file")},
    }
    Path(args.output, "best_params.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    import csv
    # instruction 20 supplement 2: rows from the stored study (complete trials; FAIL/OOM trials in oom_trials.json),
    # so that a --resume run keeps the trials of the first run
    trials_log = [{"trial": t.number, "val_auc": t.value, **t.params} for t in study.trials if t.value is not None]
    if trials_log:
        keys = list(trials_log[0].keys())
        with open(Path(args.output, "all_trials.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in sorted(trials_log, key=lambda x: -x["val_auc"]):
                w.writerow(r)

    print()
    print("=" * 62)
    print(f"Optimization finished: {args.n_trials} trials")
    print("=" * 62)
    print(f"Best val AUC: {best.value:.4f}")
    print(f"Best Trial:   #{best.number}")
    print()
    print("Best parameters:")
    for k, v in best.params.items():
        print(f"  {k:16s} : {v}")

    try:
        imp = optuna.importance.get_param_importances(study)
        print()
        print("=" * 62)
        print("Parameter importances:")
        print("=" * 62)
        for k, v in imp.items():
            print(f"  {k:16s} : {'█' * int(v * 30)} {v:.4f}")
        Path(args.output, "param_importances.json").write_text(
            json.dumps(dict(imp), indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"importance computation failed: {exc}")

    print()
    print(f"saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
