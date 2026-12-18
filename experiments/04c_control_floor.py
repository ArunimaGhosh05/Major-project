"""False-alarm floor: 100 control-only streams (seeds 100-199), no injection.
Null data only. Writes outputs/results/control_floor_*.csv. No run files.
Run from project root: python experiments/04c_control_floor.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.detectors.report import Reference, build_report

SEEDS = list(range(100, 200))

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
numeric = ds["numeric"]

train = pd.read_csv(f"{exp['paths']['pools']}/train.csv")
mon = pd.read_csv(f"{exp['paths']['pools']}/monitoring.csv")
ref = RefStats.from_pool(train, ds)
dref = Reference(train, ds, det)

rows = []
for s in SEEDS:
    stream = build_stream(mon, exp["n_batches"], exp["batch_size"],
                          make_rng("stream", s), numeric)
    for i, b in enumerate(stream):
        nb, _ = inject(b, None, 0.0, ref, make_rng("inject", "floor", s, i))
        rep = build_report("floor", i, nb, dref, det)
        rows.append(dict(seed=s, batch=i, flagged=rep["flagged_features"]))
    if (s - SEEDS[0] + 1) % 10 == 0:
        print(f"{s - SEEDS[0] + 1}/{len(SEEDS)} streams", flush=True)

df = pd.DataFrame(rows)
df["any"] = df.flagged.map(bool)

per_stream = df.groupby("seed").agg(alarm_rate=("any", "mean"))
per_stream["any_alarm"] = per_stream.alarm_rate > 0
print("\nAny-alarm rate per batch, across", len(SEEDS), "streams")
print("  mean:", round(per_stream.alarm_rate.mean(), 3),
      " std:", round(per_stream.alarm_rate.std(), 3),
      " min:", round(per_stream.alarm_rate.min(), 3),
      " max:", round(per_stream.alarm_rate.max(), 3))
print("  streams with at least one alarm:", round(per_stream.any_alarm.mean(), 3))

feat = pd.Series([f for fl in df.flagged for f in fl]).value_counts()
feat = (feat / len(df)).rename("per_batch_rate").round(4)
n_streams = df.explode("flagged").dropna(subset=["flagged"]).groupby("flagged").seed.nunique()
out = pd.concat([feat, (n_streams / len(SEEDS)).rename("share_streams").round(3)], axis=1)
print("\nPer-feature false-alarm rate (features with zero alarms are not listed)")
print(out.to_string())

Path("outputs/results").mkdir(parents=True, exist_ok=True)
per_stream.to_csv("outputs/results/control_floor_streams.csv")
out.to_csv("outputs/results/control_floor_features.csv")