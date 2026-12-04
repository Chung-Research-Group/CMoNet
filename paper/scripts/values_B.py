#!/usr/bin/env python3
"""Stage B values for the rev2 comparison (deliverable 3). get(spec) -> (value, source file, note); value None = not available.

Specs (all read from the stage B analysis root AR, the data-set numbers file DS and the IRMOF-1 grid cache):
  T:<m>:<met>[:sd]         Table 1/2 mean (or SD) over splits, R36 tables/Table1_2_numeric.csv  (met auc acc f1w mcc rec1)
  TMIN / TMAX:<m1,m2,..>:<met>   min / max of the Table means over the listed models
  SPLIT:<m>:<met>:min|max  min / max of the split averages (seed means), R36 analysis/nested_per_run.csv
  SEEDSD:<m>:<met>:min|max min / max over splits of the SD over the 3 seeds, nested_per_run.csv
  NB:<a>|<b>:<met>:diff|lo|hi|p|wins   corrected resampled t test on the split averages (make_main.py nb_test; 1/J + 0.2/0.7,
                           df J-1, J = splits with both models), nested_per_run.csv
  NBANY:<pairs;..>:<met>:diffmin|diffmax  min / max NB mean difference over several pairs
  PAIR:<a>|<b>:<met>:<col> nested_paired.csv (cols mcnemar_p, ci_lo, ci_hi, diff_pooled, fc_ci_lo, fc_ci_hi)
  CC:<model>:<TN|FP|FN|TP|n0|n1|errors|prec0|prec1|rec0|rec1>   confusion_counts.csv (3-seed ensemble, MOF units)
  PHF:<model>:min|max      nested_pred_hydrophilic_fraction.csv (percent)
  R07:<set>:<met>:<col>    moformer_subset/r07_tests.csv (set 'common set' / 'MOFormer set'; col cmonet moformer diff
                           p_nb ci_lo ci_hi n_materials)
  PARAM:<model>:min|max    param_counts.csv (millions);  PRATIO:<bench>:min|max  bench / CMoNet (Mean) per split
  SN:<json/path>           R36 analysis/section_numbers.json (the copied stdout; leading non-JSON lines skipped)
  S34:<json/path>          R36 analysis/section34_numbers.json
  LEAK:<model>:<sub>:<group_based|ungrouped|diff|n>   leakage_material.json;  LEAKSHARE  share of test MOFs with duplicate
  LEAKRANGE:<sub>:diffmin|diffmax   over the 4 models
  UNG:<model>:<acc|f1w|auc>         ungrouped minus group-based, mean of split averages (material level), nested_per_run.csv
                           vs aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv
  UNGRANGE:<models>:<mets>:min|max ; UNGALL:<model>  every ungrouped split average > every group split average (yes/no)
  S34P:<model>:<diff_pooled|ci_lo|ci_hi>   split34_paired.csv material ROC-AUC rows (each MOF once, bootstrap)
  S34PRANGE:<models>:min|max
  DS:<key>                 data-set numbers (dataset_numbers_B.py, stage B column)
  UMAP:mean|sd             train-vs-test random forest ROC-AUC of the UMAP script (umap_stats.json)
  GRID:<rev2|fixed05>:<pts15|var15|far3|farabs>   IRMOF-1 grid diagnostics (S8 definitions)
  CONST:<text>             a fixed text (setting unchanged in stage B etc.)"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SHORT = {'CMoNet (Mean)': 'Mean', 'CMoNet (Gate)': 'Gate', 'CMoNet (GCCA)': 'GCCA', 'PMTransformer': 'PMT'}


class Values:
    def __init__(self, ar, ds_csv, figbuild):
        self.AR = Path(ar); self.A = self.AR / 'main_comparison/analysis'; self.FB = Path(figbuild)
        self.c = {}
        self.ds = pd.read_csv(ds_csv).set_index('key') if Path(ds_csv).exists() else None

    def csv(self, rel):
        if rel not in self.c:
            p = self.AR / rel
            self.c[rel] = pd.read_csv(p) if p.exists() else None
        return self.c[rel]

    def js(self, rel):
        if rel not in self.c:
            p = self.AR / rel
            if not p.exists():
                self.c[rel] = None
            else:
                t = p.read_text(); t = t[t.index('{'):] if '{' in t else t
                try:
                    self.c[rel] = json.loads(t)
                except Exception:
                    self.c[rel] = None
        return self.c[rel]

    # ------------------------------------------------------------------
    def split_means(self, model, met):
        d = self.csv('main_comparison/analysis/nested_per_run.csv')
        if d is None:
            return None
        m = SHORT.get(model, model)
        x = d[d.model == m]
        if x.empty:
            return None
        g = x.groupby('fold')[met]
        n = g.size(); return g.mean()[n == 3] if (n == 3).any() else None

    def nb(self, a, b, met):
        sa, sb = self.split_means(a, met), self.split_means(b, met)
        if sa is None or sb is None:
            return None
        f = sa.index.intersection(sb.index)
        if len(f) < 2:
            return None
        dd = (sa[f] - sb[f]).values; J = len(dd)
        se = np.sqrt((1 / J + 0.2 / 0.7) * dd.var(ddof=1)); t = stats.t.ppf(0.975, J - 1)
        p = 2 * stats.t.sf(abs(dd.mean() / se), J - 1) if se > 0 else np.nan
        return dict(diff=dd.mean(), lo=dd.mean() - t * se, hi=dd.mean() + t * se, p=p, wins=f'{int((dd > 0).sum())}/{J}', J=J)

    def get(self, spec):
        try:
            return self._get(spec)
        except Exception as e:     # never stop the comparison
            return None, '', f'error {type(e).__name__}: {e}'

    def _get(self, spec):
        k, *a = spec.split(':')
        A36 = 'main_comparison/'
        if k == 'CONST':
            return ':'.join(a), '', ''
        if k in ('T', 'TMIN', 'TMAX'):
            N = self.csv(A36 + 'tables/Table1_2_numeric.csv'); src = A36 + 'tables/Table1_2_numeric.csv'
            if N is None:
                return None, src, 'missing file'
            N = N.set_index('model')
            if k == 'T':
                m = SHORT.get(a[0], a[0]); col = f'{a[1]}_{"std" if len(a) > 2 else "mean"}'
                if m not in N.index:
                    return None, src, f'no row {m}'
                ns = int(N.loc[m, 'n_splits']) if 'n_splits' in N.columns else 5
                return N.loc[m, col], src, '' if ns == 5 else f'{ns}/5 splits'
            ms = [SHORT.get(x, x) for x in a[0].split(',')]
            if not all(m in N.index for m in ms):
                return None, src, 'model missing'
            v = N.loc[ms, f'{a[1]}_mean']
            ns = N.loc[ms, 'n_splits'] if 'n_splits' in N.columns else pd.Series(5, index=ms)
            note = '' if (ns == 5).all() else 'incomplete: ' + ', '.join(f'{m} {int(n)}/5' for m, n in ns.items() if n != 5)
            return (v.min() if k == 'TMIN' else v.max()), src, note
        if k in ('SPLIT', 'SEEDSD'):
            src = A36 + 'analysis/nested_per_run.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            x = d[d.model == SHORT.get(a[0], a[0])]
            if x.empty:
                return None, src, 'no runs'
            g = x.groupby('fold')[a[1]]
            v = g.mean() if k == 'SPLIT' else g.std(ddof=1)
            v = v[g.size() == 3]
            note = '' if len(v) == 5 else f'{len(v)}/5 splits'
            return (v.min() if a[2] == 'min' else v.max()), src, note
        if k == 'NB':
            x, y = a[0].split('|'); r = self.nb(x, y, a[1]); src = A36 + 'analysis/nested_per_run.csv'
            if r is None:
                return None, src, 'not enough splits'
            return r[a[2]], src, '' if r['J'] == 5 else f'J={r["J"]} splits'
        if k == 'NBANY':
            rs = [self.nb(*p.split('|'), a[1]) for p in a[0].split(';')]
            if any(r is None for r in rs):
                return None, A36 + 'analysis/nested_per_run.csv', 'not enough splits'
            v = [r['diff'] for r in rs]
            return (min(v) if a[2] == 'diffmin' else max(v)), A36 + 'analysis/nested_per_run.csv', ''
        if k == 'PAIR':
            src = A36 + 'analysis/nested_paired.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            x, y = (SHORT.get(s, s) for s in a[0].split('|'))
            r = d[(d.A == x) & (d.B == y) & (d.metric == a[1])]
            if r.empty:
                return None, src, f'no pair {x} vs {y}'
            r = r.iloc[0]
            note = '' if 'n_splits' not in r or int(r.n_splits) == 5 else f'{int(r.n_splits)}/5 splits'
            if a[2] == 'mcnemar_p':
                m = re.search(r'p=([0-9.eE+-]+)', str(r.mcnemar))
                return (float(m.group(1)) if m else None), src, note
            return r[a[2]], src, note
        if k == 'CC':
            src = A36 + 'analysis/confusion_counts.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            d = d.set_index('model')
            if a[0] not in d.index:
                return None, src, 'no row'
            r = d.loc[a[0]]
            v = dict(TN=r.TN, FP=r.FP, FN=r.FN, TP=r.TP, n0=r.TN + r.FP, n1=r.FN + r.TP, errors=r.FP + r.FN,
                     prec0=r.TN / (r.TN + r.FN), prec1=r.TP / (r.TP + r.FP), rec0=r.TN / (r.TN + r.FP), rec1=r.TP / (r.TP + r.FN),
                     acc=(r.TN + r.TP) / r.n)[a[1]]
            ns = int(r.n_splits) if 'n_splits' in d.columns else 5
            return v, src, '' if ns == 5 else f'{ns}/5 splits'
        if k == 'PHF':
            src = A36 + 'analysis/nested_pred_hydrophilic_fraction.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            d = d.set_index(d.columns[0]); m = SHORT.get(a[0], a[0])
            if m not in d.index:
                return None, src, 'no row'
            return 100 * d.loc[m, a[1]], src, ''
        if k == 'R07':
            src = 'moformer_subset/r07_tests.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            r = d[(d.set == a[0]) & (d.metric == a[1])]
            if r.empty:
                return None, src, 'no row'
            r = r.iloc[0]
            return r[a[2]], src, '' if int(r.n_splits) == 5 else f'{int(r.n_splits)}/5 splits'
        if k in ('PARAM', 'PRATIO'):
            src = A36 + 'analysis/param_counts.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            if k == 'PARAM':
                if a[0] not in d.columns:
                    return None, src, 'no column'
                v = d[a[0]] / 1e6
            else:
                if a[0] not in d.columns or 'CMoNet (GCCA)' not in d.columns:
                    return None, src, 'no column'
                v = d[a[0]] / d['CMoNet (GCCA)']
            return (v.min() if a[1] == 'min' else v.max()), src, ''
        if k in ('SN', 'S34'):
            src = A36 + ('analysis/section_numbers.json' if k == 'SN' else 'analysis/section34_numbers.json')
            j = self.js(src)
            if j is None:
                return None, src, 'missing / unreadable file'
            for p in a[0].split('/'):
                if not isinstance(j, dict) or p not in j:
                    return None, src, f'no key {a[0]}'
                j = j[p]
            return j, src, ''
        if k in ('LEAK', 'LEAKSHARE', 'LEAKRANGE'):
            src = A36 + 'analysis/leakage_material.json'; j = self.js(src)
            if j is None:
                return None, src, 'missing file'
            if k == 'LEAKSHARE':
                return 100 * j['share_test_MOFs_with_duplicate']['share'], src, ''
            if k == 'LEAK':
                if a[0] not in j:
                    return None, src, f'no {a[0]} (ungrouped runs missing)'
                s = j[a[0]][a[1]]
                v = s['ungrouped'] - s['group_based'] if a[2] == 'diff' else s['n_material_fold_pairs'] if a[2] == 'n' else s[a[2]]
                return v, src, ''
            ms = ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer']
            if not all(m in j for m in ms):
                return None, src, 'not all 4 models'
            v = [j[m][a[0]]['ungrouped'] - j[m][a[0]]['group_based'] for m in ms]
            return (min(v) if a[1] == 'diffmin' else max(v)), src, ''
        if k in ('UNG', 'UNGRANGE', 'UNGALL'):
            src = A36 + 'analysis/aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv'
            u = self.csv(src)
            if u is None:
                return None, src, 'missing file'
            u = u.assign(model=u.model.replace({'MEFNet (Mean)': 'CMoNet (Mean)', 'MEFNet (GCCA)': 'CMoNet (GCCA)'}))
            col = {'acc': 'accuracy_material', 'f1w': 'f1_weighted_material', 'auc': 'roc_auc_material'}

            def ch(m, met, all_=False):
                x = u[u.model == m]
                if x.empty:
                    return None
                gu = x.groupby('fold')[col[met]]; su = gu.mean()[gu.size() == 3]
                sg = self.split_means(m, met)
                if sg is None or su.empty:
                    return None
                if all_:
                    return 'yes' if su.min() > sg.max() else 'no'
                return su.mean() - sg.mean(), len(su), len(sg)
            if k == 'UNGALL':
                r = ch(a[0], 'auc', True)
                return r, src, '' if r else 'runs missing'
            if k == 'UNG':
                r = ch(a[0], a[1])
                if r is None:
                    return None, src, 'runs missing'
                return r[0], src + ' + nested_per_run.csv', '' if r[1] == r[2] == 5 else f'{r[1]}/5 ungrouped, {r[2]}/5 group splits'
            rs = [ch(m, met) for m in a[0].split(',') for met in a[1].split(',')]
            if any(r is None for r in rs):
                return None, src, 'runs missing'
            v = [r[0] for r in rs]
            return (min(v) if a[2] == 'min' else max(v)), src + ' + nested_per_run.csv', ''
        if k in ('S34P', 'S34PRANGE'):
            src = A36 + 'analysis/split34_paired.csv'; d = self.csv(src)
            if d is None:
                return None, src, 'missing file'
            d = d[(d.set == 'material') & (d.metric == 'auc')].copy(); d['m'] = d.A.str.split(' | ', regex=False).str[0]
            if k == 'S34P':
                r = d[d.m == SHORT.get(a[0], a[0])]
                return (r.iloc[0][a[1]] if not r.empty else None), src, '' if not r.empty else 'no row'
            ms = [SHORT.get(x, x) for x in a[0].split(',')]
            r = d[d.m.isin(ms)]
            if len(r) < len(ms):
                return None, src, 'models missing'
            return (r.diff_pooled.min() if a[1] == 'min' else r.diff_pooled.max()), src, ''
        if k == 'DS':
            if self.ds is None or a[0] not in self.ds.index:
                return None, 'dataset_numbers.csv', 'no key'
            v = self.ds.loc[a[0], 'stageB']
            return (None if pd.isna(v) else v), 'stageB_final/<out>/rev2_comparison/dataset_numbers.csv', ''
        if k == 'UMAP':
            p = self.FB / 'umap_stats.json'
            if not p.exists():
                return None, 'umap_stats.json', 'missing'
            j = json.loads(p.read_text())
            return j['train_vs_test_rf_roc_auc_mean' if a[0] == 'mean' else 'train_vs_test_rf_roc_auc_sd'], \
                'figures/figure_data/FigureS2/umap_stats.json', ''
        if k == 'GRID':
            p = self.FB / ('data/irmof1/irmof1_grid.npz' if a[0] == 'rev2' else 'data/irmof1/irmof1_grid_fixed05.npz')
            if not p.exists():
                return None, p.name, 'missing'
            G = np.load(p); phi, d = G['phi'], G['d']
            z = (phi - phi.mean()) / phi.std(); o = np.argsort(d); dv = (phi - phi.mean()) ** 2
            cv = np.cumsum(dv[o]) / dv.sum(); cp = np.arange(1, len(d) + 1) / len(d); i = np.searchsorted(d[o], 1.5)
            v = dict(pts15=100 * cp[i], var15=100 * cv[i], far3=100 * (d > 3).mean(), farabs=np.abs(z[d > 3]).max())[a[1]]
            return v, f'figures/figure_data/FigureS8{"" if a[0] == "rev2" else "_fixed05"}/{p.name}', ''
        raise ValueError(f'unknown spec {spec}')
