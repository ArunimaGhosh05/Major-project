import numpy as np
from scipy.stats import ks_2samp


def ks_test(ref, cur):
    """Returns (statistic, p_value). NaN rows dropped."""
    r = np.asarray(ref, dtype=float)
    r = r[~np.isnan(r)]
    c = np.asarray(cur, dtype=float)
    c = c[~np.isnan(c)]
    if len(c) < 2:
        return float("nan"), float("nan")
    res = ks_2samp(r, c)
    return float(res.statistic), float(res.pvalue)


def corrected_alpha(alpha, n_tests, bonferroni):
    return alpha / n_tests if bonferroni else alpha
