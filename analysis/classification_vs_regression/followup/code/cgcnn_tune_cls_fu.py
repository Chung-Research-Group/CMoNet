# [Instruction 35 follow-up copy, made by followup/code/make_tuners_fu.py]
#!/usr/bin/env python3
"""[Instruction 35 copy of MEFNet_package/code/5_benchmarks/cgcnn/tune_cgcnn_fold.py (classification). Added only: CUDA OOM ->
trial FAIL (not 0.0) and refilled until --n_complete COMPLETE trials; trial states in all_trials.csv. Imports train_cgcnn from
the package (unchanged).]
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

sys.path.insert(0, str(legacy('MEFNet_package/code/5_benchmarks/cgcnn')))
sys.path.insert(1, str(legacy('revision/stageB_final_gcca/instr35/code')))
sys.path.insert(0, str(legacy('revision/stageB_final_gcca/instr35/followup/code')))
import oom_common as OC
OC.MAX_OOM = 10 ** 9

from train_cgcnn_cls import run, get_parser   # follow-up: package copy + --grad_accum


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
    p.add_argument("--n_complete", type=int, default=100, help="instruction 35: run until this many COMPLETE trials")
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
    p.add_argument("--storage", required=True,
                   help="e.g. sqlite:////abs/path/study.db; must not hold this study yet")
    p.add_argument("--lr_range", type=float, nargs=2, default=None, help="R28: widened lr range")
    p.add_argument("--wd_range", type=float, nargs=2, default=None, help="R28: widened weight_decay range")
    args = p.parse_args()
    if args.lr_range:
        SEARCH_SPACE["lr"] = ("float", *args.lr_range)
    if args.wd_range:
        SEARCH_SPACE["weight_decay"] = ("float", *args.wd_range)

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
        import gc, torch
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
                           "val_auc": best_auc, **chosen, "grad_accum": k_used})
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
        load_if_exists=False)
    class _StopAtN:
        def __call__(self, st, tr):
            if sum(t.state.name == "COMPLETE" for t in st.trials) >= args.n_complete:
                st.stop()
    study.optimize(objective, n_trials=3 * args.n_complete + 20, catch=(OC.OOMTrial,), callbacks=[_StopAtN()])

    best = study.best_trial
    out = {
        "model": "CGCNN",
        "best_val_auc": best.value,
        "best_trial": best.number,
        "best_params": best.params,
        "n_trials": args.n_trials,
        "n_complete": sum(t.state.name == "COMPLETE" for t in study.trials),
        "n_fail": sum(t.state.name == "FAIL" for t in study.trials),
        "n_grad_accum": sum(t.user_attrs.get("grad_accum", 1) > 1 and t.state.name == "COMPLETE" for t in study.trials),
        "best_grad_accum": best.user_attrs.get("grad_accum", 1),
        "search_ranges": {"lr": SEARCH_SPACE["lr"][1:], "weight_decay": SEARCH_SPACE["weight_decay"][1:]},
        "searched_params": list(SEARCH_SPACE.keys()),
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "seed": args.seed,
        "train_seed": args.train_seed,
        "optuna_version": optuna.__version__,
        "data": {k: getattr(args, k) for k in ("data_root", "split_file", "group_file", "graph_cache", "storage")},
    }
    Path(args.output, "best_params.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    import csv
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
