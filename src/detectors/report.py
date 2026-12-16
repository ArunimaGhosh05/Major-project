import numpy as np

from src.detectors.psi import make_edges, bin_props, psi
from src.detectors.ks import ks_test, corrected_alpha
from src.detectors.categorical import ref_props, chi2_test


class Reference:
    """Reference stats from the train pool. Build once, reuse for every batch."""

    def __init__(self, train, ds, det):
        self.numeric = ds["numeric"]
        self.categorical = ds["categorical"]
        self.train = train
        self.edges = {f: make_edges(train[f], det["psi_bins"]) for f in self.numeric}
        self.bin_p = {f: bin_props(train[f], self.edges[f]) for f in self.numeric}
        self.cat_p = {f: ref_props(train[f]) for f in self.categorical}


def _num(x):
    """NaN becomes None so the JSON stays valid."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def build_report(run_id, batch_idx, batch, ref, det, bonferroni=None):
    """One report per batch. No cause inside.
    Numeric feature: two records (PSI, KS). Categorical: one record (chi2).
    For KS and chi2, 'threshold' is the alpha used (corrected if Bonferroni is on).
    A feature goes in flagged_features if any of its records fires, or if
    missing_frac >= det['missing_alert'] (only when that key is set in detectors.yaml)."""
    bonf = det["bonferroni"] if bonferroni is None else bonferroni
    n_tests = len(ref.numeric) + len(ref.categorical)
    alpha = corrected_alpha(det["ks_alpha"], n_tests, bonf)
    miss_thr = det.get("missing_alert")

    records, flagged = [], set()

    def add(f, ftype, method, score, thr, p, mf, hit):
        records.append({
            "feature": f, "type": ftype, "method": method,
            "score": _num(score), "threshold": float(thr),
            "p_value": _num(p), "missing_frac": mf, "drift_detected": bool(hit),
        })
        if hit:
            flagged.add(f)

    for f in ref.numeric:
        mf = float(batch[f].isna().mean())
        s = psi(ref.bin_p[f], batch[f], ref.edges[f])
        add(f, "numeric", "PSI", s, det["psi_alert"], None, mf, s >= det["psi_alert"])
        stat, p = ks_test(ref.train[f], batch[f])
        add(f, "numeric", "KS", stat, alpha, p, mf, (not np.isnan(p)) and p < alpha)
        if miss_thr is not None and mf >= miss_thr:
            flagged.add(f)

    for f in ref.categorical:
        mf = float(batch[f].isna().mean())
        stat, p, _ = chi2_test(ref.cat_p[f], batch[f])
        add(f, "categorical", "chi2", stat, alpha, p, mf, (not np.isnan(p)) and p < alpha)
        if miss_thr is not None and mf >= miss_thr:
            flagged.add(f)

    return {"run_id": run_id, "batch": batch_idx,
            "features": records, "flagged_features": sorted(flagged)}