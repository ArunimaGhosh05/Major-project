"""Segment size sweep: 3 sizes x 10 reporting seeds = 30 injected runs.
Control floor comes from the main-grid control seg-highsev-hightier_s<seed>_ctl.
Run from project root: python experiments/03_segment_sweep.py"""
import sys
import json
import math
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

SIZES = [0.01, 0.05, 0.25]
SEVERITY = "high"
TIER = "high"
CTL_NAME = "seg-highsev-hightier"
SEGMENTS = ["contract_mtm", "fiber"]
SEG_COLUMN = {"contract_mtm": "contract", "fiber": "internet_service"}

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
tiers, numeric = exp["shap_tiers"], ds["numeric"]
onset = exp["onset"]
reports_dir = Path(exp["paths"]["reports"])

train = pd.read_csv(f"{exp['paths']['pools']}/train.csv")
mon = pd.read_csv(f"{exp['paths']['pools']}/monitoring.csv")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)


def segment_name(seed, feature):
    for k in range(len(SEGMENTS)):
        name = SEGMENTS[(seed + k) % len(SEGMENTS)]
        if SEG_COLUMN.get(name) != feature:
            return name
    raise ValueError(f"no valid segment for {feature}")


def make_cfg(seed, size):
    feature = tiers[TIER][seed % len(tiers[TIER])]
    cfg = {"cause": "segment", "severity": SEVERITY, "features": [feature],
           "segment": {"name": segment_name(seed, feature), "size_frac": size}}
    if feature in numeric:
        cfg["direction"] = 1 if seed % 2 == 0 else -1
    return cfg


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


seeds = exp["seeds"]["reporting"]
streams = {s: build_stream(mon, exp["n_batches"], exp["batch_size"],
                           make_rng("stream", s), numeric) for s in seeds}

# pre-check: segment must fit in every batch before anything is written
problems = []
for s in seeds:
    for size in SIZES:
        cfg = make_cfg(s, size)
        for i, b in enumerate(streams[s]):
            try:
                segment_mask(b, ref.segments[cfg["segment"]["name"]], size,
                             make_rng("fitcheck", "sweep", s, i))
            except ValueError as e:
                problems.append(f"seed {s} size {size} batch {i}: {e}")
if problems:
    print(f"{len(problems)} fit problems. First 10:")
    for p in problems[:10]:
        print(" ", p)
    sys.exit(1)

rows = []
for s in seeds:
    for size in SIZES:
        cfg = make_cfg(s, size)
        name = f"sweep-p{int(size * 100):02d}"
        run_id = f"{name}_s{s}_inj"
        brecs, reports = [], []
        for i, b in enumerate(streams[s]):
            drifted = i >= onset
            strength = 1.0 if drifted else 0.0
            nb, info = inject(b, cfg, strength, ref, make_rng("inject", name, s, i))
            brecs.append(make_batch_record(i, drifted, strength, info))
            reports.append(build_report(run_id, i, nb, dref, det))
        run = make_run_record(run_id, s, cfg, exp, tier=TIER)
        write_run(run, brecs, exp)
        write_reports(reports, exp)

        feat = cfg["features"][0]
        post = [feat in r["flagged_features"] for r in reports[onset:]]
        ctl_path = reports_dir / f"run_{CTL_NAME}_s{s}_ctl.json"
        ctl = json.load(open(ctl_path))[onset:]
        ctl_post = [feat in r["flagged_features"] for r in ctl]
        rows.append(dict(size=size, seed=s, feature=feat, segment=cfg["segment"]["name"],
                         hit=any(post), post_rate=sum(post) / len(post),
                         delay=next((j for j, x in enumerate(post) if x), None),
                         ctl_hit=any(ctl_post), ctl_post_rate=sum(ctl_post) / len(ctl_post)))
    print(f"seed {s} done", flush=True)

df = pd.DataFrame(rows)
out = []
for size, g in df.groupby("size"):
    n, k = len(g), int(g.hit.sum())
    lo, hi = wilson(k, n)
    out.append(dict(size=size, n=n, hit=round(k / n, 3), ci_lo=lo, ci_hi=hi,
                    post_rate=round(g.post_rate.mean(), 3),
                    median_delay=g.delay.median(),
                    ctl_hit=round(g.ctl_hit.mean(), 3),
                    ctl_post_rate=round(g.ctl_post_rate.mean(), 3)))
res = pd.DataFrame(out)
Path("outputs/results").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/results/segment_sweep_runs.csv", index=False)
res.to_csv("outputs/results/segment_sweep.csv", index=False)
print("\nSegment size sweep (high severity, high tier)")
print(res.to_string(index=False))