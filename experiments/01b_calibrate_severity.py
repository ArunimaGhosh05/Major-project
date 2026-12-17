"""Calibrate 'low' severity so detection grows with severity.
Tuning seeds only. Writes config/severity.yaml and outputs/results/severity_calibration.csv.

Run from project root:
    python experiments/01b_calibrate_severity.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer import inject as inj_mod
from src.data_layer.inject import inject, RefStats
from src.detectors.report import Reference, build_report
from src.detectors.psi import psi
from src.detectors.ks import ks_test, corrected_alpha
from src.detectors.categorical import chi2_test

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
numeric, categorical = ds["numeric"], ds["categorical"]
tiers = exp["shap_tiers"]

TARGET = 0.5
POOL = "tuning"                      # use "monitoring" only if 01_tune_thresholds.py did
seeds = exp["seeds"]["tuning"]
onset = exp["onset"]
PARAMS = inj_mod.PARAMS

tier_feats = tiers["high"] + tiers["low"]
num_f = [f for f in tier_feats if f in numeric]
cat_f = [f for f in tier_feats if f in categorical]

KNOBS = {
    "cov_num": dict(cause="covariate", param="delta_sigma", feats=num_f,
                    ladder=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]),
    "cov_cat": dict(cause="covariate", param="cat_move_frac", feats=cat_f,
                    ladder=[0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]),
    "dq_num":  dict(cause="data_quality", param="scale_factor", feats=num_f,
                    dq_mode="scale", ladder=[1.02, 1.05, 1.10, 1.15, 1.20, 1.30, 1.50]),
    "dq_cat":  dict(cause="data_quality", param="missing_frac", feats=cat_f,
                    dq_mode="missing", ladder=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]),
}

pool = pd.read_csv(f"{exp['paths']['pools']}/{POOL}.csv")
train = pd.read_csv(f"{exp['paths']['pools']}/train.csv")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)
streams = {s: build_stream(pool, exp["n_batches"], exp["batch_size"],
                           make_rng("stream", s), numeric) for s in seeds}


def direction(seed):
    return 1 if seed % 2 == 0 else -1


def cfg_for(k, f, sev, seed):
    cfg = {"cause": k["cause"], "severity": sev, "features": [f]}
    if k["cause"] == "covariate" and f in numeric:
        cfg["direction"] = direction(seed)
    if k["cause"] == "data_quality":
        cfg["dq_mode"] = k["dq_mode"]
    return cfg


alpha = corrected_alpha(det["ks_alpha"], len(numeric) + len(categorical), det["bonferroni"])
miss_thr = det.get("missing_alert")


def feature_flagged(f, nb):
    """Same rule as build_report, but for one feature only."""
    col = nb[f]
    if miss_thr is not None and col.isna().mean() >= miss_thr:
        return True
    if f in numeric:
        if psi(dref.bin_p[f], col, dref.edges[f]) >= det["psi_alert"]:
            return True
        _, p = ks_test(dref.train[f], col)
        return (not np.isnan(p)) and p < alpha
    _, p, _ = chi2_test(dref.cat_p[f], col)
    return (not np.isnan(p)) and p < alpha


def post_onset_hits(stream, cfg, f, tag, seed):
    hits = []
    for i in range(onset, len(stream)):
        nb = stream[i] if cfg is None else inject(
            stream[i], cfg, 1.0, ref, make_rng("inject", tag, seed, i))[0]
        hits.append(feature_flagged(f, nb))
    return hits


def summarize(hits):
    first = next((j for j, h in enumerate(hits) if h), None)
    return dict(hit=any(hits), post_rate=sum(hits) / len(hits), delay=first)


# guard: the fast rule must agree with build_report
chk = streams[seeds[0]][onset]
for f in tier_feats:
    nb, _ = inject(chk, cfg_for(KNOBS["cov_num"], f, "low", seeds[0]), 1.0, ref, make_rng("chk"))
    assert feature_flagged(f, nb) == (f in build_report("cal", onset, nb, dref, det)["flagged_features"]), f

ctl = {(s, f): any(post_onset_hits(streams[s], None, f, "cal-ctl", s))
       for s in seeds for f in tier_feats}

rows = []
for name, k in KNOBS.items():
    orig_low = PARAMS[k["cause"]][k["param"]]["low"]
    levels = [("low", v) for v in k["ladder"]] + [("high", PARAMS[k["cause"]][k["param"]]["high"])]
    for sev, v in levels:
        PARAMS[k["cause"]][k["param"]][sev] = v
        for seed in seeds:
            for f in k["feats"]:
                hits = post_onset_hits(streams[seed], cfg_for(k, f, sev, seed), f,
                                       f"cal-{name}-{sev}-{v}-{f}", seed)
                rows.append(dict(knob=name, severity=sev, value=v, seed=seed, feature=f,
                                 **summarize(hits), ctl_hit=ctl[(seed, f)]))
    PARAMS[k["cause"]][k["param"]]["low"] = orig_low
    print(f"{name} done", flush=True)

df = pd.DataFrame(rows)
Path("outputs/results").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/results/severity_calibration.csv", index=False)

summ = (df.groupby(["knob", "severity", "value"])
          .agg(hit=("hit", "mean"), post_rate=("post_rate", "mean"),
               delay=("delay", "median"), ctl_hit=("ctl_hit", "mean"), n=("hit", "size"))
          .round(3).reset_index())
print("\n", summ.to_string(index=False))

chosen = {}
for name, k in KNOBS.items():
    low = summ[(summ.knob == name) & (summ.severity == "low")].copy()
    low["gap"] = (low.hit - TARGET).abs()
    best = low.loc[low.gap.idxmin()]          # ties go to the weaker value
    chosen.setdefault(k["cause"], {})[k["param"]] = float(best.value)
    high = summ[(summ.knob == name) & (summ.severity == "high")].iloc[0]
    print(f"\n{name}: low={best.value} (hit {best.hit}, floor {best.ctl_hit}); high hit {high.hit}")
    if best.gap > 0.15:
        print("  WARNING: no ladder value near target. Edit the ladder and rerun.")
    if high.hit < 0.9:
        print("  WARNING: high severity below 0.9 hit rate.")

with open("config/severity.yaml", "w") as fh:
    yaml.safe_dump(chosen, fh, sort_keys=False)
print("\nWrote config/severity.yaml:\n", yaml.safe_dump(chosen, sort_keys=False))