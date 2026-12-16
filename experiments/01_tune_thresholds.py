# on tuning seeds only
"""01: check control false alarms on the tuning seeds. Changes no threshold.
Streams come from the tuning pool, reference is the train pool.
The monitoring pool is not touched here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import Counter

import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.detectors.report import Reference, build_report

exp = yaml.safe_load(open("config/experiment.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
pools = exp["paths"]["pools"]
train = pd.read_csv(f"{pools}/train.csv")
tuning = pd.read_csv(f"{pools}/tuning.csv")
dref = Reference(train, ds, det)

LIMIT = 0.05  # pass line for Bonferroni on
rows = []
feat_counts = {"on": Counter(), "off": Counter()}

for seed in exp["seeds"]["tuning"]:
    stream = build_stream(tuning, exp["n_batches"], exp["batch_size"],
                          make_rng("stream", seed), ds["numeric"])
    for label, bonf in (("on", True), ("off", False)):
        n_alarm = 0
        for i, b in enumerate(stream):
            rep = build_report(f"tune_s{seed}", i, b, dref, det, bonferroni=bonf)
            if rep["flagged_features"]:
                n_alarm += 1
                feat_counts[label].update(rep["flagged_features"])
        rows.append({"seed": seed, "bonferroni": label,
                     "alarm_batches": n_alarm, "batches": len(stream)})

df = pd.DataFrame(rows)
df["rate"] = (df["alarm_batches"] / df["batches"]).round(3)
print(df.to_string(index=False))

tot = df.groupby("bonferroni")[["alarm_batches", "batches"]].sum()
tot["rate"] = (tot["alarm_batches"] / tot["batches"]).round(3)
print("\nBatch-level false-alarm rate (any feature flagged), all tuning seeds:")
print(tot.to_string())

for label in ("on", "off"):
    print(f"\nTop flagged features, Bonferroni {label}:", feat_counts[label].most_common(5))

rate_on = tot.loc["on", "rate"]
print("\nBonferroni on:", "PASS" if rate_on < LIMIT else "ABOVE 5%, look at the top features before any decision",
      f"(rate {rate_on})")
print("Bonferroni off is expected to be high. Report it as a result, not a bug.")