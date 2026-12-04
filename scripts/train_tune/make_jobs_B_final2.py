#!/usr/bin/env python3
"""[Instruction 25 copy of make_jobs_B_final.py: final params from params_final2/ (filled tuning); a job is written only for a
model whose study's best_params differ from params_final_incomplete_tuning_20261127/ (unchanged models keep their runs);
an existing run dir of a changed model is renamed <run>_incomplete_tuning_20261127 first; train_reg_B.py + oom_accum_retry.py
(OOM -> batch/2 x 2 accumulation); CGCNN gets the same fallback; MOFormer / PMT are not retrained (settings unchanged);
queue jobs_B_final2.tsv, logs queue_logs_final2/.]
Instruction 20 R59-2 / instruction 24: stage B regression retraining queue (jobs_B_final.tsv, appended, never rewritten).
A job is added only when the final params of its tuning study exist (stageB/params_final/<study>.json, written by
finalize_B.py after the supplement-2 OOM re-runs and the R28 boundary check) and its run folder does not exist.
Model -> tuning group (as instruction 11): best_none, abl_novol_mean -> T1; best_gcca -> T2; best_gate -> T3;
abl_nogrid, abl_graphonly -> T4; abl_nograph, abl_gridonly -> T5; abl_nochg_mean -> T6; abl_graphonly_nochg -> T7.
Training: stageA_regression/code/train_reg_A.py (SmoothL1 beta 1, raw log10 K_H, group weights; 300 epochs / patience 30
defaults), wrapped in v3_oom_retry.py (OOM -> batch halved). Data: v3 noOMS 2,674 (stageB/data), grids_v3_all (fixed05),
split_v2keep_cn cv5 folds, norm_v2keep_cn, CrystalNets groups_2676. Seeds 22/32/42. Disk logged after each run (< 10 GB
-> STOP). Experiments: group (10 models x 5 folds), ungrouped (Mean, T1 fold k), time (Mean T1 f0, Graph only T4 f0,
Graph only w/o charge T7 f0). Usage: make_jobs_B_final.py add"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
PY = ROOT / 'envs/ysh_charge/bin/python'; ENV = 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'
TR = B / 'code/train_reg_B.py'; PF_OLD = B / 'params_final_incomplete_tuning_20261127'
PF, PE, RV, OL = B / 'params_final2', B / 'params_exp2', B / 'runs', B / 'oom_log2'
LAB, TGT, GD, GRID = B / 'data/labels_v3.csv', B / 'data/target_v3.csv', B / 'data/graphs_v3_all', I / 'grids_v3_all'
GRP = I / 'grouping_cn/groups_2676/split_assignment_new.csv'
CV, NCV = I / 'split_v2keep_cn/cv5_folds', I / 'norm_v2keep_cn'
SEEDS, FOLDS = (22, 32, 42), range(5)
MODELS = {'best_none': ('--fusion_type none', 'T1_none'), 'best_gate': ('--fusion_type gate', 'T3_gate'),
          'best_gcca': ('--fusion_type gcca', 'T2_gcca'), 'abl_novol_mean': ('--fusion_type none --no_volume', 'T1_none'),
          'abl_nochg_mean': ('--fusion_type none --no_charge', 'T6_nochg_mean'),
          'abl_nogrid': ('--fusion_type gate --no_grid', 'T4_nogrid'),
          'abl_graphonly': ('--fusion_type gate --no_grid --no_volume', 'T4_nogrid'),
          'abl_graphonly_nochg': ('--fusion_type gate --no_grid --no_volume --no_charge', 'T7_graphonly_nochg'),
          'abl_nograph': ('--fusion_type none --no_graph', 'T5_nograph'),
          'abl_gridonly': ('--fusion_type none --no_graph --no_volume', 'T5_nograph')}
Q = B / 'jobs_fill_B.tsv'   # same queue as the tuning fill (fill jobs first = priority)
lab = {l.split(',')[0]: int(l.split(',')[1]) for l in open(LAB).read().split('\n')[1:] if l}
W = I / 'features_withOMS_add'; LABW = W / 'labels_withOMS_reg_5126.csv'   # R33: 6 structures without K_H left out (regression)
lab.update({l.split(',')[0]: int(l.split(',')[1]) for l in open(LABW).read().split('\n')[1:] if l})


def changed(study):
    """instruction 25: retrain only when the filled tuning changed the best hyperparameters"""
    n, o = PF / f'{study}.json', PF_OLD / f'{study}.json'
    return n.exists() and json.loads(n.read_text())['best_params'] != json.loads(o.read_text())['best_params']


def params(out, g, k, sf):
    src = PF / f'tuneB_{g}_f{k}.json'
    if not src.exists() or not changed(f'tuneB_{g}_f{k}'):
        return None
    fp = json.loads(src.read_text()); tr = json.loads(Path(sf).read_text())['train']; s = sum(lab[m] for m in tr)
    d = {'fixed_params': {'n_strong': s, 'n_weak': len(tr) - s}, 'best_params': fp['best_params'], 'source': str(src),
         'split_file': str(sf)}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        assert json.loads(out.read_text()) == d, out
    else:
        out.write_text(json.dumps(d, indent=2))
    return out


def job(name, exp, run, s, flags, pf, sf, ns, gdir=GD, labf=LAB, tgt=TGT, grid=GRID, grp=GRP):
    rd = RV / exp
    cmd = (f'{ENV} {PY} {TR} --run_name {run} --seed {s} {flags} --params_json {pf} --label_file {labf} --target_file {tgt} '
           f'--graph_dir {gdir} --grid_dir {grid} --grid_format fixed05 --norm_stats_file {ns} --split_file {sf} '
           f'--group_file {grp} --result_dir {rd}')
    cmd = (f'{PY} {B}/code/oom_accum_retry.py {pf} {rd / run} {OL}/{run}.json -- {cmd} && '
           f'{PY} -I {B}/code/disk_log.py {B} {B}/queue_logs_fill {run}')
    return (name, 1, 1, REV / 'code', rd / run / 'test_predictions.csv', '-', cmd), rd / run


CV5 = ROOT / 'cv5_work'; BEN = CV5 / 'MEFNet_classifier/3_Benchmark'; PYP = ROOT / 'envs/ysh_pmt3/bin/python'


def bench():
    """CGCNN (stage B tuned params C_k, CMoNet common setting), MOFormer and PMTransformer (original regression settings
    of stage A, unchanged; data of make_bench_data_B.py)."""
    rows = []; DL = f'{PY} -I {B}/code/disk_log.py {B} {B}/queue_logs_fill'
    for k in FOLDS:
        src = PF / f'tuneB_C_cgcnn_f{k}.json'
        if not src.exists() or not changed(f'tuneB_C_cgcnn_f{k}'):
            continue
        bp = json.loads(src.read_text())['best_params']
        hp = ' '.join(f'--{x} {bp[x]}' for x in ('lr', 'weight_decay', 'batch_size', 'atom_fea_len', 'n_conv', 'h_fea_len', 'n_h'))
        for s in SEEDS:
            run = f'cgcnn_f{k}_s{s}'; rd = RV / 'cgcnn'
            cmd = (f'{PY} -I {B}/code/cgcnn_reg_B.py --run_name {run} --seed {s} --data_root {B}/data/cgcnn_root '
                   f'--graph_cache {B}/data/cgcnn_root/_graph_cache --result_dir {rd} --max_epochs 300 --patience 30 {hp} '
                   f'--split_file {CV}/split_fold{k}.json --group_file {GRP} --target_file {TGT} --loss smoothl1 --target_norm none'
                   )
            cmd = (f'{{ {cmd} ; }} || {{ mv {rd}/{run} {rd}/{run}.oom_bs{bp["batch_size"]} 2>/dev/null; echo "[accum fallback] batch '
                   f'{bp["batch_size"] // 2} x 2"; {cmd} --batch_size {bp["batch_size"] // 2} --grad_accum 2 ; }} && {DL} {run}')   # instruction 25
            rows.append(((f'B_{run}', 1, 1, BEN / '1_CGCNN', rd / run / 'test_predictions.csv', '-', cmd), rd / run))
    # MOFormer / PMTransformer: original settings, not affected by the re-tuning -> not retrained (instruction 25)
    return rows


def add():
    have = {l.split('\t')[0] for l in open(Q)} if Q.exists() else set()
    rows = []
    for k in FOLDS:
        for name, (fl, g) in MODELS.items():
            pf = params(PE / f'group/{name}_fold{k}.json', g, k, CV / f'split_fold{k}.json')
            if pf:
                rows += [job(f'B_{name}_f{k}_s{s}', 'group', f'{name}_f{k}_s{s}', s, fl, pf, CV / f'split_fold{k}.json',
                             NCV / f'cv5_fold{k}.json') for s in SEEDS]
    U = I / 'split_other/ungrouped'
    for k in FOLDS:
        ns = I / f'norm_other/ungrouped_fold{k}.json'
        pf = params(PE / f'ungrouped/best_none_fold{k}.json', 'T1_none', k, U / f'split_fold{k}.json') if ns.exists() else None
        if pf:
            rows += [job(f'B_ungrouped_best_none_f{k}_s{s}', 'ungrouped', f'ungrouped_best_none_f{k}_s{s}', s,
                         MODELS['best_none'][0], pf, U / f'split_fold{k}.json', ns) for s in SEEDS]
    sp, ns = I / 'split_other/time/split_time.json', I / 'norm_other/time.json'
    for name in ('best_none', 'abl_graphonly', 'abl_graphonly_nochg'):
        pf = params(PE / f'time/{name}_time.json', MODELS[name][1], 0, sp) if ns.exists() else None
        if pf:
            rows += [job(f'B_time_{name}_s{s}', 'time', f'{name}_time_s{s}', s, MODELS[name][0], pf, sp, ns) for s in SEEDS]
    for k in FOLDS:                                                     # R48: Graph only (T4 fold k) on charge controls
        pf = PE / f'group/abl_graphonly_fold{k}.json'
        if (PF / f'tuneB_T4_nogrid_f{k}.json').exists() and pf.exists():
            for v in ('elemmean', 'shuffled', 'eqeq'):
                rows += [job(f'B_r48_graphonly_{v}_f{k}_s{s}', 'R48', f'graphonly_{v}_f{k}_s{s}', s, MODELS['abl_graphonly'][0], pf,
                             CV / f'split_fold{k}.json', NCV / f'cv5_fold{k}.json', gdir=B / f'data/graphs_{v}_all') for s in SEEDS]
    SW, NW = I / 'split_withOMS_cn/cv5_folds_reg', I / 'norm_withOMS_cn_reg'   # R33 with OMS (5,126 with K_H)
    for k in FOLDS:
        if not (NW / f'withoms_fold{k}.json').exists():
            continue
        for name in ('best_none', 'abl_graphonly'):
            pf = params(PE / f'R33_withoms/{name}_withoms_fold{k}.json', MODELS[name][1], k, SW / f'split_fold{k}.json')
            if pf:
                rows += [job(f'B_r33_{name}_withoms_f{k}_s{s}', 'R33_withoms', f'{name}_withoms_f{k}_s{s}', s, MODELS[name][0], pf,
                             SW / f'split_fold{k}.json', NW / f'withoms_fold{k}.json', gdir=W / 'graphs_all', labf=LABW,
                             tgt=W / 'target_withOMS.csv', grid=W / 'grids_all', grp=I / 'grouping_cn/groups_withOMS/split_assignment_new.csv')
                         for s in SEEDS]
    rows += bench()
    for k in FOLDS:                    # instruction 20 step 7 (optional, last in the queue): Graph only, log10 K_H clipped to [-6, 0]
        pf = PE / f'group/abl_graphonly_fold{k}.json'
        if (PF / f'tuneB_T4_nogrid_f{k}.json').exists() and pf.exists():
            rows += [job(f'B_clip_graphonly_f{k}_s{s}', 'clip6_0', f'graphonly_clip_f{k}_s{s}', s, MODELS['abl_graphonly'][0], pf,
                         CV / f'split_fold{k}.json', NCV / f'cv5_fold{k}.json', tgt=B / 'data/target_v3_clip6_0.csv') for s in SEEDS]
    new = [(r, d) for r, d in rows if r[0] not in have]
    for r, d in new:                                   # instruction 25: keep the first-tuning run under a new name
        if d.exists():
            dst = d.with_name(d.name + '_incomplete_tuning_20261127'); assert not dst.exists(), dst; d.rename(dst)
        assert not d.exists(), f'{d} exists (stage B runs are never overwritten)'
    OL.mkdir(parents=True, exist_ok=True)
    with open(Q, 'a') as f:
        for r, _ in new:
            f.write('\t'.join(map(str, r)) + '\n')
    print(len(new), 'jobs added ->', Q, f'(total {len(have) + len(new)})')


if __name__ == '__main__':
    assert sys.argv[1:] == ['add']
    add()
