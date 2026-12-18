"""Compare detector variants on numeric features. Tuning seeds only.
Run from project root:  python experiments/01d_detector_variants.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats, PARAMS
from src.detectors.report import Reference
from src.detectors.psi import psi
from src.detectors.ks import ks_test, corrected_alpha

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
numeric = ds["numeric"]
onset, n_batches, bsize = exp["onset"], exp["n_batches"], exp["batch_size"]
seeds = exp["seeds"]["tuning"]
EXTRA_CTL = list(range(2000, 2030))   # control-only streams (null distribution); [] to disable

P = exp["paths"]["pools"]
train = pd.read_csv(f"{P}/train.csv")
pool = pd.read_csv(f"{P}/tuning.csv")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)
A = corrected_alpha(det["ks_alpha"], len(numeric) + len(ds["categorical"]), det["bonferroni"])

VARIANTS = {
    "base":    dict(psi=0.2,  alpha=A,    w=1),     # current detector
    "ks_only": dict(psi=None, alpha=A,    w=1),     # does PSI ever fire?
    "psi0.1":  dict(psi=0.1,  alpha=A,    w=1),     # lower PSI threshold
    "ks_a01":  dict(psi=0.2,  alpha=0.01, w=1),     # looser KS alpha
    "win3":    dict(psi=0.2,  alpha=A,    w=3),     # last 3 batches pooled
    "win5":    dict(psi=0.2,  alpha=A,    w=5),
}
ORDER = list(VARIANTS)

streams = {s: build_stream(pool, n_batches, bsize, make_rng("stream", s), numeric)
           for s in seeds + EXTRA_CTL}


def flagged(f, x, v):
    if v["psi"] is not None and psi(dref.bin_p[f], x, dref.edges[f]) >= v["psi"]:
        return True
    _, p = ks_test(dref.train[f], x)
    return (not np.isnan(p)) and p < v["alpha"]


def flags(f, cols, v):
    w = v["w"]
    return [flagged(f, pd.concat(cols[max(0, i - w + 1): i + 1]), v) for i in range(len(cols))]


def cols_for(stream, cfg, f, tag, seed):
    """Feature column of every batch; injection starts at onset."""
    return [b[f] if cfg is None or i < onset else
            inject(b, cfg, 1.0, ref, make_rng("inject", tag, seed, i))[0][f]
            for i, b in enumerate(stream)]


rows = []
for f in numeric:
    scen = [("covariate", x) for x in (0.02, 0.03, 0.05)] + \
           [("data_quality", x) for x in (1.03, 1.05, 1.10, 1.20)]
    for cause, lvl in scen:
        if cause == "covariate":
            PARAMS["covariate"]["delta_sigma"]["low"] = lvl
        else:
            PARAMS["data_quality"]["scale_factor"]["low"] = lvl
        for seed in seeds:
            cfg = {"cause": cause, "severity": "low", "features": [f]}
            if cause == "covariate":
                cfg["direction"] = 1 if seed % 2 == 0 else -1
            else:
                cfg["dq_mode"] = "scale"
            cols = cols_for(streams[seed], cfg, f, f"v-{f}-{cause}-{lvl}", seed)
            for name, v in VARIANTS.items():
                h = flags(f, cols, v)[onset:]
                rows.append(dict(feature=f, cause=cause, level=lvl, seed=seed, variant=name,
                                 hit=float(any(h)), post_rate=float(np.mean(h)),
                                 delay=next((j for j, x in enumerate(h) if x), np.nan)))
    print(f, "done", flush=True)

ctl = []
for seed, st in streams.items():
    for f in numeric:
        cols = [b[f] for b in st]
        for name, v in VARIANTS.items():
            h = flags(f, cols, v)
            ctl.append(dict(feature=f, seed=seed, variant=name,
                            fa_batch=float(np.mean(h)), fa_run=float(any(h[onset:]))))

df, cdf = pd.DataFrame(rows), pd.DataFrame(ctl)
Path("outputs/results").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/results/detector_variants_tuning.csv", index=False)
cdf.to_csv("outputs/results/detector_variants_controls.csv", index=False)

idx = ["feature", "cause", "level"]
print("\nHit rate (any flag from onset), 5 tuning seeds")
print(df.pivot_table(index=idx, columns="variant", values="hit")[ORDER].round(2).to_string())
print("\nShare of post-onset batches flagged")
print(df.pivot_table(index=idx, columns="variant", values="post_rate")[ORDER].round(2).to_string())
print("\nMedian delay in batches after onset (blank = never)")
print(df.pivot_table(index=idx, columns="variant", values="delay", aggfunc="median")[ORDER].round(1).to_string())
print("\nControl false alarms (per batch, and any alarm after onset)")
print(cdf.groupby("variant")[["fa_batch", "fa_run"]].mean().loc[ORDER].round(4).to_string())
print()
print(cdf.groupby(["feature", "variant"])[["fa_batch", "fa_run"]].mean().round(4).unstack("variant")["fa_batch"][ORDER].to_string())