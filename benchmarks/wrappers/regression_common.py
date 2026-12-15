"""Shared helpers of the benchmark regression trainers (CGCNN, MOFormer, PMTransformer, random forest).

Same definitions as for CMoNet: target log10 K_H from the 'K_H(mmol/g) Pa)' column; evaluation unit = (duplicate group,
class) with the mean prediction and mean target of its structures; hydrophilic when the prediction is >= -3; the
prediction is the ROC-AUC score; sample weight 1/n per (group, class) unit of the training set, no class weight.
"""
import os as _os; from pathlib import Path as _P
ROOT = _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists()))  # repository root
import os as _os; from pathlib import Path as _P
ROOT = _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists()))  # repository root
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

FIG1 = ROOT / 'data/target.csv'


def load_target(path=FIG1):
    """log10 K_H of every structure."""
    t = pd.read_csv(path, usecols=['coreid', 'K_H(mmol/g) Pa)'])
    v = np.log10(t['K_H(mmol/g) Pa)'].astype(float))
    assert not (v == -3).any()
    return dict(zip(t.coreid, v))


def group_weights(ids, labels, groups):
    """Loss weight of every structure: 1 / size of its (group, label) unit."""
    keys = [f"{groups.get(i, i)}__{int(l)}" for i, l in zip(ids, labels)]
    cnt = Counter(keys)
    return {i: 1.0 / cnt[k] for i, k in zip(ids, keys)}


def reg_metrics(y_true_bin, t, p):
    """Regression metrics and the classification metrics at log10 K_H = -3."""
    t, p = np.asarray(t, float), np.asarray(p, float); yh = (p >= -3).astype(int); y = np.asarray(y_true_bin, int)
    out = dict(mae=float(np.mean(np.abs(p - t))), rmse=float(np.sqrt(np.mean((p - t) ** 2))),
               r2=float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)), spearman=float(spearmanr(t, p).correlation),
               accuracy=float(accuracy_score(y, yh)), f1_weighted=float(f1_score(y, yh, average='weighted')),
               mcc=float(matthews_corrcoef(y, yh)),
               recall_hydrophilic=float(recall_score(y, yh, zero_division=0)),
               recall_hydrophobic=float(recall_score(1 - y, 1 - yh, zero_division=0)))
    out['auc'] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
    return out


def evaluate_frame(ids, y_true, pred, groups, target):
    """Structure-level frame + material/structure metrics."""
    d = pd.DataFrame(dict(mof_id=list(ids), y_true=np.asarray(y_true, int), log10_KH_pred=np.asarray(pred, float)))
    d['group_id'] = d.mof_id.map(lambda i: groups.get(i, i))
    d['log10_KH_true'] = d.mof_id.map(target)
    assert d.log10_KH_true.notna().all()
    m = d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'log10_KH_pred']].mean()
    res = {f'{k}_material': v for k, v in reg_metrics(m.y_true, m.log10_KH_true, m.log10_KH_pred).items()}
    res.update({f'{k}_structure': v for k, v in reg_metrics(d.y_true, d.log10_KH_true, d.log10_KH_pred).items()})
    res['n_materials'] = int(len(m)); res['n_structures'] = int(len(d))
    return res, d[['mof_id', 'group_id', 'y_true', 'log10_KH_true', 'log10_KH_pred']]
