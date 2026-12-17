"""Detection metrics from logs. No detector code here.
Reads outputs/runs and outputs/reports. Localization uses the first alarm
batch (>= onset) only. No alarm = detection miss, not a localization score."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

exp = yaml.safe_load(open("config/experiment.yaml"))
runs_dir = Path(exp["paths"]["runs"])
reports_dir = Path(exp["paths"]["reports"])
onset = exp["onset"]
OUT = Path("outputs/metrics")   # change here if you want another folder
OUT.mkdir(parents=True, exist_ok=True)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def analyse(run, reports):
    reports = sorted(reports, key=lambda r: r["batch"])
    n_post = len(reports) - onset
    truth = set(run["features"] or [])
    alarms = [r["batch"] for r in reports if r["flagged_features"]]
    pre = [b for b in alarms if b < onset]
    post = [b for b in alarms if b >= onset]
    first = post[0] if post else None
    hit_batches = [r["batch"] for r in reports
                   if r["batch"] >= onset and set(r["flagged_features"]) & truth]
    out = {
        "run_id": run["run_id"], "is_control": run["is_control"],
        "cause": run["cause"], "severity": run["severity"],
        "tier": run["tier"], "seed": run["seed"],
        "pre_onset_alarm_rate": len(pre) / onset,
        "post_onset_alarm_rate": len(post) / n_post,
        "detected": first is not None,
        "first_alarm_batch": first,
        "delay": None if first is None else first - onset,
        "hit_delay": (hit_batches[0] - onset) if hit_batches else None,
        "precision": np.nan, "recall": np.nan,
    }
    if first is not None and truth:
        rep = next(r for r in reports if r["batch"] == first)
        flagged = set(rep["flagged_features"])
        n_hit = len(flagged & truth)
        out["precision"] = n_hit / len(flagged)
        out["recall"] = n_hit / len(truth)
    return out


rows = []
for rp in sorted(runs_dir.glob("run_*.json")):
    run = load_json(rp)
    if not isinstance(run, dict) or "run_id" not in run or "is_control" not in run:
        print("skip (not a run record):", rp.name)
        continue
    rep_path = reports_dir / rp.name
    if not rep_path.exists():
        print("no report file for:", run["run_id"])
        continue
    reports = load_json(rep_path)
    if isinstance(reports, dict):
        reports = [reports]
    rows.append(analyse(run, reports))

df = pd.DataFrame(rows)
df = df[df.run_id.str.contains("sev")].copy()   # main grid ids only; drops old pilot runs
df.to_csv(OUT / "per_run.csv", index=False)

inj = df[~df.is_control].copy()
ctl = df[df.is_control].copy()
print(f"runs read: {len(df)}  injected: {len(inj)}  controls: {len(ctl)}")

# matched control: same name and seed
ctl_det = ctl.set_index("run_id")["detected"].rename("ctl_detected")
inj["ctl_id"] = inj.run_id.str.replace("_inj", "_ctl", regex=False)
inj = inj.join(ctl_det, on="ctl_id")
inj["tier"] = inj.tier.fillna("none")
inj["feature_hit"] = inj.hit_delay.notna().astype(float)
inj.loc[inj.cause == "concept", "feature_hit"] = np.nan   # no injected feature

summary = inj.groupby(["cause", "severity", "tier"]).agg(
    n=("run_id", "size"),
    detection_rate=("detected", "mean"),
    ctl_detection_rate=("ctl_detected", "mean"),
    median_delay=("delay", "median"),
    feature_hit_rate=("feature_hit", "mean"),
    median_hit_delay=("hit_delay", "median"),
    precision=("precision", "mean"),
    recall=("recall", "mean"),
).round(3)
summary.to_csv(OUT / "summary.csv")

print("\nInjected runs, by cause / severity / tier")
print(summary.to_string())
print("\nControls: mean pre-onset alarm rate:",
      round(ctl.pre_onset_alarm_rate.mean(), 3))
print("Controls: mean post-onset alarm rate (chance):",
      round(ctl.post_onset_alarm_rate.mean(), 3))