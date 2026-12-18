"""Sensitivity: batch size x Bonferroni, covariate low severity, high tier.
In memory only. Writes outputs/results/sensitivity.csv and sensitivity_runs.csv.
Run from project root: python experiments/04_sensitivity.py"""
import sys
import math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.detectors.report import Reference, build_report

BATCH_SIZES = [200, 500, 1000]
BONF = [True, False]
SEVERITY = "low"
TIER = "high"

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det0 = yaml.safe_load(open("config/detectors.yaml"))
tiers, numeric = exp["shap_tiers"], ds["numeric"]
onset = exp["onset"]

train = pd.read_csv(f"{exp['paths']['pools']}/train.csv")
mon = pd.read_csv(f"{exp['paths']['pools']}/monitoring.csv")
ref = RefStats.from_pool(train, ds)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(c + h, 3)


def make_cfg(seed):
    feature = tiers[TIER][seed % len(tiers[TIER])]
    cfg = {"cause": "covariate", "severity": SEVERITY, "features": [feature]}
    if feature in numeric:
        cfg["direction"] = 1 if seed % 2 == 0 else -1
    return cfg


def run(stream, cfg, dref, det, control, seed, tag):
    flags = []
    for i, b in enumerate(stream):
        drifted = (not control) and i >= onset
        nb, _ = inject(b, None if control else cfg, 1.0 if drifted else 0.0,
                       ref, make_rng("inject", tag, seed, i))
        rep = build_report("sens", i, nb, dref, det)
        flags.append(rep["flagged_features"])
    return flags


seeds = exp["seeds"]["reporting"]
rows = []
for bs in BATCH_SIZES:
    streams = {s: build_stream(mon, exp["n_batches"], bs, make_rng("stream", s), numeric)
               for s in seeds}
    for bonf in BONF:
        det = {**det0, "bonferroni": bonf}
        dref = Reference(train, ds, det)
        for s in seeds:
            cfg = make_cfg(s)
            feat = cfg["features"][0]
            tag = f"sens-{bs}-{int(bonf)}"
            inj = run(streams[s], cfg, dref, det, False, s, tag)
            ctl = run(streams[s], cfg, dref, det, True, s, tag)
            post = [feat in f for f in inj[onset:]]
            cpost = [feat in f for f in ctl[onset:]]
            rows.append(dict(batch_size=bs, bonferroni=bonf, seed=s, feature=feat,
                             hit=any(post), post_rate=sum(post) / len(post),
                             delay=next((j for j, x in enumerate(post) if x), None),
                             ctl_hit=any(cpost), ctl_post_rate=sum(cpost) / len(cpost),
                             ctl_pre_alarm=sum(bool(f) for f in ctl[:onset]) / onset))
    print(f"batch size {bs} done", flush=True)

df = pd.DataFrame(rows)
out = []
for (bs, bonf), g in df.groupby(["batch_size", "bonferroni"]):
    n, k = len(g), int(g.hit.sum())
    lo, hi = wilson(k, n)
    out.append(dict(batch_size=bs, bonferroni=bonf, n=n, hit=round(k / n, 3),
                    ci_lo=lo, ci_hi=hi, post_rate=round(g.post_rate.mean(), 3),
                    median_delay=g.delay.median(),
                    ctl_hit=round(g.ctl_hit.mean(), 3),
                    ctl_post_rate=round(g.ctl_post_rate.mean(), 3),
                    ctl_any_alarm_pre=round(g.ctl_pre_alarm.mean(), 3)))
res = pd.DataFrame(out)
Path("outputs/results").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/results/sensitivity_runs.csv", index=False)
res.to_csv("outputs/results/sensitivity.csv", index=False)
print("\nSensitivity: covariate, low severity, high tier")
print(res.to_string(index=False))