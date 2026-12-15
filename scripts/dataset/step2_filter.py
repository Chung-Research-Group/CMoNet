#!/usr/bin/env python3
"""Step 2. Filter the CoRE MOF 2024 ASR structures and write the labels and K_H targets.

Stage 1  structure checks: a structure is kept if it passes all four checks
         MOFClassifier  CLscore >= 0.5 (scores from step 1, computed on the CIF files)
         MOSAEC         none of the flags impossible, unknown, zero_valence, noint_flag, low_prob_1/2/3/multi
         MOFChecker     no atomic overlap, no over-/undercoordinated C, N, H, no suspicious terminal oxo, no lone
                        molecule, no high charges; has metal, has carbon, is porous
         Chen-Manz      no overlapping, under_carbon, over_carbon or isolated atoms
         A structure that a check did not evaluate is removed.
Stage 2  remove structures without a water label (KH_Classes none, unknown, KH_1, eq_none)
Stage 3  remove structures with open metal sites (Has OMS = Yes)

Labels: hydrophilic (1) = KH_Classes strong, strong_high_loading, superstrong, superstrong_high_loading;
hydrophobic (0) = weak, weak_KH, superweak. Target: K_H(mmol/g) Pa) of the water table.

  python scripts/dataset/step2_filter.py --asr core/ASR_data.csv --water core/ASR_water.csv \
      --checkers core/checkers --mofclassifier work/mofclassifier_scores.csv --outdir work/filtered

Outputs in --outdir: ASR_data_without_error.csv (after stage 1), ..._unlabeled.csv (stage 2), ..._unlabeled_OMS.csv
(stage 3), id_prop_{withOMS,noOMS}_binary.csv, labels.csv (mof_id,label) and target.csv
(coreid, K_H(mmol/g) Pa)) of the structures without open metal sites, filter_summary.csv, filter_log.txt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNLABELED = ['none', 'unknown', 'KH_1', 'eq_none']
QUATERNARY = {'superstrong': 3, 'superstrong_high_loading': 3, 'strong': 2, 'strong_high_loading': 2,
              'weak': 1, 'weak_KH': 1, 'superweak': 0}
BINARY = {k: int(v >= 2) for k, v in QUATERNARY.items()}
MOSAEC_FLAGS = ['impossible', 'unknown', 'zero_valence', 'noint_flag', 'low_prob_1', 'low_prob_2', 'low_prob_3',
                'low_prob_multi']
MOFCHECKER_FALSE = ['has_atomic_overlaps', 'has_overcoordinated_c', 'has_overcoordinated_n', 'has_overcoordinated_h',
                    'has_suspicious_terminal_oxo', 'has_undercoordinated_c', 'has_undercoordinated_n',
                    'has_lone_molecule', 'has_high_charges']
MOFCHECKER_TRUE = ['has_metal', 'has_carbon', 'is_porous']
CHEN_MANZ_FALSE = ['overlapping', 'under_carbon', 'over_carbon', 'isolated']
KH_COL = 'K_H(mmol/g) Pa)'


def checker(path, cols_false, cols_true=()):
    """Pass (True) or fail (False) of every structure in the result file of one structure checker."""
    d = pd.read_csv(path)
    missing = [c for c in ['id', *cols_false, *cols_true] if c not in d.columns]
    if missing:
        sys.exit(f'{path}: missing columns {missing}')
    ok = ~d[cols_false].astype(bool).any(axis=1)
    if cols_true:
        ok &= d[list(cols_true)].astype(bool).all(axis=1)
    return set(d['id']), set(d.loc[ok, 'id'])


def main():
    """Filter the structures and write the tables, labels and targets."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--asr', required=True, help='CoRE MOF 2024 ASR table (coreid, KH_Classes, Has OMS, ...)')
    p.add_argument('--water', required=True, help='CoRE MOF 2024 water Henry table (coreid, K_H(mmol/g) Pa))')
    p.add_argument('--checkers', required=True,
                   help='folder with MOSAEC/, MOFChecker/, Chen-Manz/ each holding CoREMOF_v8.csv')
    p.add_argument('--mofclassifier', required=True, help='MOFClassifier scores: step 1 output (coreid, CLscore), or MOFClassifier/CoREMOF_v8.csv (id, CLscore)')
    p.add_argument('--clscore_min', type=float, default=0.5)
    p.add_argument('--outdir', required=True)
    a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(*x):
        """Print a line and keep it for the log file."""
        s = ' '.join(str(v) for v in x); print(s); lines.append(s)

    df0 = pd.read_csv(a.asr)
    ids0 = set(df0.coreid)
    if df0.coreid.duplicated().any():
        sys.exit('duplicate coreid in the ASR table')
    log(f'input: {len(df0)} structures, {df0.shape[1]} columns')

    mc = pd.read_csv(a.mofclassifier).rename(columns={'id': 'coreid'})
    mc = mc[mc.CLscore.notna()]
    C = Path(a.checkers)
    checks = {
        'MOFClassifier': (set(mc.coreid), set(mc.coreid[mc.CLscore >= a.clscore_min])),
        'MOSAEC': checker(C / 'MOSAEC/CoREMOF_v8.csv', MOSAEC_FLAGS),
        'MOFChecker': checker(C / 'MOFChecker/CoREMOF_v8.csv', MOFCHECKER_FALSE, MOFCHECKER_TRUE),
        'Chen-Manz': checker(C / 'Chen-Manz/CoREMOF_v8.csv', CHEN_MANZ_FALSE),
    }
    rows = []
    log('\nStage 1  structure checks')
    log(f"  {'check':15s} {'evaluated':>9s} {'not eval':>9s} {'failed':>7s} {'passed':>7s} {'removed':>8s} {'only here':>9s}")
    for name, (ev, ps) in checks.items():
        others = set.intersection(ids0, *[checks[o][1] for o in checks if o != name])
        r = dict(stage='Stage1', item=name, evaluated=len(ids0 & ev), not_evaluated=len(ids0 - ev),
                 failed=len((ids0 & ev) - ps), passed=len(ids0 & ps), removed=len(ids0 - ps),
                 unique_removed=len(others - ps))
        rows.append(r)
        log(f"  {name:15s} {r['evaluated']:9d} {r['not_evaluated']:9d} {r['failed']:7d} {r['passed']:7d} "
            f"{r['removed']:8d} {r['unique_removed']:9d}")
    keep = set.intersection(ids0, *[ps for _, ps in checks.values()])
    df1 = df0[df0.coreid.isin(keep)].copy()
    log(f'  Stage 1: {len(df0)} - {len(df0) - len(df1)} = {len(df1)}')

    log('\nStage 2  remove structures without a water label')
    for c in UNLABELED:
        n = int((df1.KH_Classes == c).sum()); rows.append(dict(stage='Stage2', item=c, removed=n))
        log(f'  {c:12s} {n:6d}')
    df2 = df1[~df1.KH_Classes.isin(UNLABELED)].copy()
    unknown = set(df2.KH_Classes.dropna()) - set(QUATERNARY)
    if unknown or df2.KH_Classes.isna().any():
        sys.exit(f'unexpected KH_Classes values: {unknown or "NaN"}')
    log(f'  Stage 2: {len(df1)} - {len(df1) - len(df2)} = {len(df2)}')

    log('\nStage 3  remove structures with open metal sites')
    oms = df2['Has OMS'].astype(str).str.strip().str.lower().map({'yes': True, 'no': False})
    if oms.isna().any():
        sys.exit(f"unexpected 'Has OMS' values: {df2.loc[oms.isna(), 'Has OMS'].unique()[:5]}")
    df3 = df2[~oms].copy()
    rows.append(dict(stage='Stage3', item='hasOMS==Yes', removed=int(oms.sum())))
    log(f'  Stage 3: {len(df2)} - {int(oms.sum())} = {len(df3)}')
    for nm, rm, rem in [('input', 0, len(df0)), ('Stage1 error', len(df0) - len(df1), len(df1)),
                        ('Stage2 unlabeled', len(df1) - len(df2), len(df2)), ('Stage3 OMS', len(df2) - len(df3), len(df3))]:
        rows.append(dict(stage='cascade', item=nm, removed=rm, remaining=rem))

    def labelled(d):
        """The table with the binary and four-class labels from the K_H classes."""
        d = d.copy()
        d['KH_Label_quaternary'] = d.KH_Classes.map(QUATERNARY).astype('Int64')
        d['KH_Label_binary'] = d.KH_Classes.map(BINARY).astype('Int64')
        return d

    df1.to_csv(out / 'ASR_data_without_error.csv', index=False)
    labelled(df2).to_csv(out / 'ASR_data_without_error_unlabeled.csv', index=False)
    labelled(df3).to_csv(out / 'ASR_data_without_error_unlabeled_OMS.csv', index=False)
    for tag, d in (('withOMS', labelled(df2)), ('noOMS', labelled(df3))):
        for scheme in ('binary',):
            d[['coreid', f'KH_Label_{scheme}']].rename(columns={f'KH_Label_{scheme}': 'KH_Label'}).to_csv(
                out / f'id_prop_{tag}_{scheme}.csv', index=False)

    # labels and K_H of the structures without open metal sites, sorted by coreid
    w = pd.read_csv(a.water)[['coreid', KH_COL, 'KH_Classes']].set_index('coreid')
    d3 = labelled(df3).set_index('coreid').sort_index()
    miss = d3.index.difference(w.index)
    if len(miss):
        sys.exit(f'{len(miss)} structures without a row in the water table, e.g. {list(miss[:3])}')
    kh = w.loc[d3.index, KH_COL]
    bad = kh.isna() | ~np.isfinite(kh)
    if bad.any():
        sys.exit(f'{int(bad.sum())} structures without a finite K_H, e.g. {list(kh.index[bad][:3])}')
    agree = ((np.log10(kh) > -3).astype(int) == d3.KH_Label_binary.astype(int)).mean()
    log(f'\nlabels: {len(d3)} structures, {int(d3.KH_Label_binary.sum())} hydrophilic; '
        f'label = (log10 K_H > -3) for {100 * agree:.2f}% of them')
    pd.DataFrame({'mof_id': d3.index, 'label': d3.KH_Label_binary.astype(int).values}).to_csv(out / 'labels.csv', index=False)
    pd.DataFrame({'coreid': d3.index, KH_COL: kh.values}).to_csv(out / 'target.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'filter_summary.csv', index=False)
    (out / 'filter_log.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
