import numpy as np
from scipy.stats import chisquare


def ref_props(series):
    """Reference category shares, from the train pool."""
    return series.value_counts(normalize=True)


def chi2_test(ref_p, cur):
    """Chi-square vs reference shares. Returns (statistic, p_value, n_unseen).
    NaN rows dropped. Categories not in reference are counted in n_unseen, not tested."""
    cur = cur.dropna()
    counts = cur.value_counts().reindex(ref_p.index, fill_value=0)
    n_unseen = int(len(cur) - counts.sum())
    n = counts.sum()
    if n == 0:
        return float("nan"), float("nan"), n_unseen
    stat, p = chisquare(counts, ref_p * n)
    return float(stat), float(p), n_unseen