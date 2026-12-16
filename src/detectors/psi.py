import numpy as np

EPS = 1e-4  # stops log(0) when a bin is empty


def make_edges(ref, n_bins=10):
    """Inner bin edges from reference quantiles. Duplicates removed (tenure has ties)."""
    x = np.asarray(ref, dtype=float)
    x = x[~np.isnan(x)]
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs)


def bin_props(values, edges):
    """Share of rows in each bin. NaN rows dropped."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    idx = np.searchsorted(edges, x, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi(ref_props, cur_values, edges):
    cur = np.clip(bin_props(cur_values, edges), EPS, None)
    ref = np.clip(ref_props, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))