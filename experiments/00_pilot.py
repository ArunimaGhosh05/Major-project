"""Pilot: 5 injected + 5 matching controls. Checks stream, inject, logging.
Quick KS / chi-square check here is throwaway. Real detectors come later."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import pandas as pd
import yaml
from src.data_layer.logger import make_run_record, make_batch_record, write_run, write_reports
from src.detectors.report import Reference, build_report

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.data_layer.logger import make_run_record, make_batch_record, write_run

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
tiers = exp["shap_tiers"]


def read_pool(name):  # change here if pools are parquet
    return pd.read_csv(f"{exp['paths']['pools']}/{name}.csv")


train, mon = read_pool("train"), read_pool("monitoring")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)
numeric, categorical = ds["numeric"], ds["categorical"]


def pick(tier, kind):
    pool = numeric if kind == "num" else categorical
    return next(f for f in tiers[tier] if f in pool)


# 5 injected configs. Features come from the tier file, not hardcoded.
PILOT = [
    ("cov_num",  "high", {"cause": "covariate", "severity": "high",
                          "features": [pick("high", "num")], "direction": 1}),
    ("cov_cat",  "high", {"cause": "covariate", "severity": "high",
                          "features": [pick("high", "cat")]}),
    ("dq_miss",  "low",  {"cause": "data_quality", "severity": "high",
                          "features": [pick("low", "num")], "dq_mode": "missing"}),
    ("segment",  "high", {"cause": "segment", "severity": "high",
                          "features": [pick("high", "num")],
                          "segment": {"name": "contract_mtm", "size_frac": 0.25}}),
    ("concept",  "high", {"cause": "concept", "severity": "high", "features": [],
                          "segment": {"name": "fiber", "size_frac": 0.25}}),
]
# NOTE: segment names must match keys in dataset.yaml -> segments. Fix the 2 names above if different.

# reference proportions for categorical check
ref_props = {f: train[f].value_counts(normalize=True) for f in categorical}
n_tests = len(numeric) + len(categorical)
alpha = det["ks_alpha"] / (n_tests if det["bonferroni"] else 1)


def quick_check(batch):
    """Return list of features that fire. Throwaway."""
    fired = []
    for f in numeric:
        x = batch[f].dropna()
        if len(x) > 1 and ks_2samp(x, train[f]).pvalue < alpha:
            fired.append(f)
        if batch[f].isna().mean() > 0.05 and f not in fired:
            fired.append(f)  # missing-value flag
    for f in categorical:
        c = batch[f].value_counts().reindex(ref_props[f].index, fill_value=0)
        if chisquare(c, ref_props[f] * c.sum()).pvalue < alpha:
            fired.append(f)
    return fired


rows = []
for seed, (name, tier, cfg) in enumerate(PILOT):
    stream = build_stream(mon, exp["n_batches"], exp["batch_size"],
                          make_rng("stream", seed), numeric)
    for control in (False, True):
        run_cfg = None if control else cfg
        run_id = f"{name}_s{seed}_{'ctl' if control else 'inj'}"
        brecs, reports, pre_alarm, first_hit, hit_feats = [], [], 0, None, []
        for i, b in enumerate(stream):
            drifted = (not control) and i >= exp["onset"]
            strength = 1.0 if drifted else 0.0
            nb, info = inject(b, run_cfg, strength, ref,
                              make_rng("inject", name, seed, i))
            brecs.append(make_batch_record(i, drifted, strength, info))
            rep = build_report(run_id, i, nb, dref, det)
            reports.append(rep)
            fired = rep["flagged_features"]
            if fired and i < exp["onset"]:
                pre_alarm += 1
            if fired and i >= exp["onset"] and first_hit is None:
                first_hit, hit_feats = i, fired
        run = make_run_record(run_id, seed, run_cfg, exp, tier=None if control else tier)
        write_run(run, brecs, exp)
        rows.append({"run": run_id, "pre_onset_alarms": pre_alarm,
                     "first_alarm_batch": first_hit, "features": hit_feats[:4]})
        write_reports(reports, exp)

print(pd.DataFrame(rows).to_string(index=False))
print("\nPASS if: controls have few alarms (expect about 5% of batches),",
      "injected fire at batch >= 15 on the right feature.",
      "concept run should stay QUIET (labels only, features untouched). That is correct.")
