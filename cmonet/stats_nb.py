"""Decision 3 of instruction 3 (same as analyze_training.nb_rule): split-wise seed means of ROC-AUC (5 values per model),
Nadeau-Bengio corrected paired t-test (variance x (1/5 + 0.2/0.7), df 4), 95% CI. Evaluation unit (group_id, y_true)."""
import numpy as np
from scipy import stats


def nb(fa, fb, a='A', b='B'):
    """fa, fb: pandas Series indexed by fold (split-wise seed means). Returns dict for A - B."""
    d = (fa - fb).dropna()
    J = len(d); mean = d.mean(); s2 = d.var(ddof=1)
    se = np.sqrt((1 / J + 0.2 / 0.7) * s2)
    t = mean / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    q = stats.t.ppf(0.975, df=J - 1)
    return dict(A=a, B=b, **{f'diff_fold{k}': float(v) for k, v in d.items()}, mean_A=float(fa.mean()), mean_B=float(fb.mean()),
                mean_diff=float(mean), n_A_better=f'{int((d > 0).sum())}/{J}', nb_t=float(t), nb_df=J - 1, nb_p=float(p),
                ci95_lo=float(mean - q * se), ci95_hi=float(mean + q * se))
