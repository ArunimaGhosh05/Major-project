"""Main grid: 140 injected + 140 matching controls on the monitoring pool.
Follows 00_pilot.py. Detectors never see the cause.

Run from project root:
    python experiments/02_main_grid.py        # all 10 reporting seeds
    python experiments/02_main_grid.py 1      # smoke run, first 1 seed only

Rotation rules (approved):
    feature   = tiers[tier][seed % 4]
        segment   = [contract_mtm, fiber][seed % 2]   (skip if feature defines the segment)
    direction = +1 if seed is even else -1   (numeric covariate / segment only)
    data_quality: numeric -> scale, categorical -> missing
    segment and concept use size_frac 0.25
    concept has no tier: run once per seed per severity
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.data_layer.logger import make_run_record, make_batch_record, write_run, write_reports
from src.detectors.report import Reference, build_report
from src.data_layer.segments import segment_mask

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
tiers = exp["shap_tiers"]
numeric, categorical = ds["numeric"], ds["categorical"]

SEGMENTS = ["contract_mtm", "fiber"]
SEG_COLUMN = {"contract_mtm": "contract", "fiber": "internet_service"}
SEG_SIZE = 0.25
SEVERITIES = ["low", "high"]
TIERS = ["high", "low"]


def read_pool(name):  # change here if pools are parquet
    return pd.read_csv(f"{exp['paths']['pools']}/{name}.csv")


train, mon = read_pool("train"), read_pool("monitoring")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)


def direction(seed):
    return 1 if seed % 2 == 0 else -1


def segment_cfg(seed, feature=None):
    """Rotate by seed. Skip a segment whose defining column is the injected feature."""
    for k in range(len(SEGMENTS)):
        name = SEGMENTS[(seed + k) % len(SEGMENTS)]
        if SEG_COLUMN.get(name) != feature:
            return {"name": name, "size_frac": SEG_SIZE}
    raise ValueError(f"no valid segment for feature {feature}")

def segment_problems(stream, seg, seed, label):
    """Dry run segment_mask on every real batch. Return list of problems."""
    out = []
    for i, b in enumerate(stream):
        try:
            segment_mask(b, ref.segments[seg["name"]], seg["size_frac"],
                         make_rng("fitcheck", label, seed, i))
        except ValueError as e:
            out.append(f"{label} seed {seed} segment {seg['name']} "
                       f"size {seg['size_frac']} batch {i}: {e}")
    return out


def make_cfg(cause, severity, tier, seed):
    if cause == "concept":
        return {"cause": "concept", "severity": severity, "features": [],
                "segment": segment_cfg(seed)}
    feature = tiers[tier][seed % len(tiers[tier])]
    is_num = feature in numeric
    cfg = {"cause": cause, "severity": severity, "features": [feature]}
    if cause == "covariate":
        if is_num:
            cfg["direction"] = direction(seed)
    elif cause == "data_quality":
        cfg["dq_mode"] = "scale" if is_num else "missing"
    elif cause == "segment":
        cfg["segment"] = segment_cfg(seed, feature)
        if is_num:
            cfg["direction"] = direction(seed)
    return cfg


def cells():
    """Yield (name, tier, cause, severity). 12 + 2 = 14 cells per seed."""
    for cause, short in [("data_quality", "dq"), ("covariate", "cov"), ("segment", "seg")]:
        for sev in SEVERITIES:
            for tier in TIERS:
                yield f"{short}-{sev}sev-{tier}tier", tier, cause, sev
    for sev in SEVERITIES:
        yield f"con-{sev}sev", None, "concept", sev


def run_one(name, seed, stream, cfg, tier, control):
    run_id = f"{name}_s{seed}_{'ctl' if control else 'inj'}"
    run_cfg = None if control else cfg
    brecs, reports = [], []
    pre_alarm, first_hit, hit_feats = 0, None, []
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
    write_reports(reports, exp)
    return {"run": run_id, "cause": cfg["cause"], "severity": cfg["severity"],
            "tier": tier, "seed": seed, "kind": "ctl" if control else "inj",
            "pre_onset_alarms": pre_alarm, "first_alarm_batch": first_hit,
            "features": hit_feats[:4]}


seeds = exp["seeds"]["reporting"]
if len(sys.argv) > 1:
    seeds = seeds[:int(sys.argv[1])]

streams = {s: build_stream(mon, exp["n_batches"], exp["batch_size"],
                           make_rng("stream", s), numeric) for s in seeds}

# pre-check: every segment must fit in every batch, before anything is written
problems = []
for seed in seeds:
    for name, tier, cause, sev in cells():
        cfg = make_cfg(cause, sev, tier, seed)
        if "segment" in cfg:
            problems += segment_problems(streams[seed], cfg["segment"], seed, name)
if problems:
    print(f"{len(problems)} segment fit problems. First 10:")
    for p in problems[:10]:
        print(" ", p)
    sys.exit(1)

rows, done = [], 0
total = len(seeds) * len(list(cells())) * 2
for seed in seeds:
    stream = streams[seed]
    for name, tier, cause, sev in cells():
        cfg = make_cfg(cause, sev, tier, seed)
        for control in (False, True):
            rows.append(run_one(name, seed, stream, cfg, tier, control))
            done += 1
            if done % 10 == 0:
                print(f"{done}/{total} runs done", flush=True)

df = pd.DataFrame(rows)
print(f"\nDone. {len(df)} runs. Injected: {(df.kind == 'inj').sum()}, controls: {(df.kind == 'ctl').sum()}")

inj = df[df.kind == "inj"].copy()
inj["detected"] = inj.first_alarm_batch.notna()
inj["pre_rate"] = inj.pre_onset_alarms / exp["onset"]
ctl = df[df.kind == "ctl"].copy()
ctl["pre_rate"] = ctl.pre_onset_alarms / exp["onset"]

print("\nInjected: detected runs / total, by cause and severity")
print(inj.groupby(["cause", "severity"]).detected.agg(["sum", "count"]).to_string())
print("\nMean pre-onset alarm rate (alarms / 15 batches)")
print(" injected:", round(inj.pre_rate.mean(), 3), "  controls:", round(ctl.pre_rate.mean(), 3))
print("\nConcept runs: first alarm and features")
print(df[df.cause == "concept"][["run", "pre_onset_alarms", "first_alarm_batch", "features"]].to_string(index=False))
print("\nPASS if: runs written = 280 (full run). Control pre-onset alarm rate about 0.05 to 0.12.",
      "This table counts ANY alarm and saturates. Concept equals its control by design.",
      "Use src/evaluation/detect_metrics.py for feature hit rates.")