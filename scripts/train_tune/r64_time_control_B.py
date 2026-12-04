#!/usr/bin/env python3
"""R64 (time-split control, PI rule) on the stage B v3 noOMS dataset (2,674 structures, CrystalNets groups_2676).

The PI script revision/R64_from_PI/CMoNet_3차검토_확인계산/rf_time_control.py is run UNCHANGED (subprocess, cwd = a
figbuild-like folder). It reads data/dataset/fig1_data.csv and data/splits/split_assignment_new.csv relative to cwd,
builds its own descriptor features and trains its own RandomForestClassifier (KH_Label_binary, group x class weight),
so the wrapper only has to provide those two files:
  r64/figbuild_paper/  -> symlinks to MEFNet_package (2,611 / paper groups): reproduction check of the PI output
  r64/figbuild_v3/     -> 2,674 stage B structures: rows of the v3 bundle ASR table
                          (stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv, identical to
                          fig1_data.csv on the 2,609 common for every column the script uses), KH_Label_binary from
                          stageB/data/labels_v3.csv, 'K_H(mmol/g) Pa)' from stageB/data/target_v3.csv; groups from
                          stageB_input/grouping_cn/groups_2676/split_assignment_new.csv (coreid, group_id).
CPU only: CUDA_VISIBLE_DEVICES='', the PI script uses n_jobs=-1, so the process is pinned to 16 cores (taskset) and
LOKY_MAX_CPU_COUNT=16.
Usage: CUDA_VISIBLE_DEVICES= python3 r64_time_control_B.py
"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os, subprocess, sys
from pathlib import Path
import pandas as pd

REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
PKG = REV.parent / 'MEFNet_package/data'
PI = REV / 'R64_from_PI/CMoNet_3차검토_확인계산/rf_time_control.py'
OUT = B / 'r64'
CORES = os.environ.get('R64_CORES', '48-63')


def build_paper():
    d = OUT / 'figbuild_paper/data'
    for sub, src in (('dataset/fig1_data.csv', PKG / 'dataset/fig1_data.csv'),
                     ('splits/split_assignment_new.csv', PKG / 'splits/split_assignment_new.csv')):
        p = d / sub; p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.symlink_to(src)
    return d.parent


def build_v3():
    d = OUT / 'figbuild_v3/data'
    f1 = d / 'dataset/fig1_data.csv'; sp = d / 'splits/split_assignment_new.csv'
    if f1.exists() and sp.exists():
        return d.parent
    a = pd.read_csv(I / 'mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv')
    lab = pd.read_csv(B / 'data/labels_v3.csv'); t = pd.read_csv(B / 'data/target_v3.csv')
    m = a[a.coreid.isin(lab.mof_id)].copy(); assert len(m) == 2674 and not m.coreid.duplicated().any()
    L = dict(zip(lab.mof_id, lab.label.astype(int)))
    assert (m.KH_Label_binary.astype(int).values == m.coreid.map(L).values).all()
    m['KH_Label_binary'] = m.coreid.map(L).astype(int)
    m = m.drop(columns=[c for c in m.columns if c.startswith('K_H(')]).merge(t, on='coreid', how='left')
    assert m['K_H(mmol/g) Pa)'].notna().all()
    g = pd.read_csv(I / 'grouping_cn/groups_2676/split_assignment_new.csv', usecols=['coreid', 'group_id'])
    g = g[g.coreid.isin(m.coreid)]; assert len(g) == 2674
    f1.parent.mkdir(parents=True, exist_ok=True); sp.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(f1, index=False); g.to_csv(sp, index=False)
    return d.parent


def run(cwd, tag):
    out = OUT / f'pi_rf_time_control_{tag}_output.txt'
    if out.exists():
        print('exists, skipped:', out); print(out.read_text()); return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LOKY_MAX_CPU_COUNT='16', OMP_NUM_THREADS='16',
               OPENBLAS_NUM_THREADS='16', MKL_NUM_THREADS='16')
    r = subprocess.run(['taskset', '-c', CORES, sys.executable, str(PI)], cwd=cwd, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'{tag} failed:\n{r.stderr}')
    out.write_text(r.stdout); print(tag); print(r.stdout)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    run(build_paper(), 'paper')
    run(build_v3(), 'v3')
