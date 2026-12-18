import json
from pathlib import Path

import pandas as pd
import yaml

exp = yaml.safe_load(open("config/experiment.yaml"))
P, onset = exp["paths"], exp["onset"]


def hits(reports, feats):
    """Per post-onset batch: was an injected feature flagged? (concept has no feature: any flag)"""
    return [bool(set(feats) & set(r["flagged_features"])) if feats else bool(r["flagged_features"])
            for r in reports]


def summary():
    rows = []
    for f in sorted(Path(P["runs"]).glob("run_*sev*_inj.json")):
        run = json.load(open(f))
        inj = json.load(open(Path(P["reports"]) / f.name))[onset:]
        ctl = json.load(open(Path(P["reports"]) / f.name.replace("_inj", "_ctl")))[onset:]
        h, c = hits(inj, run["features"]), hits(ctl, run["features"])
        rows.append(dict(cause=run["cause"], severity=run["severity"], tier=run["tier"],
                         seed=run["seed"], feature=",".join(run["features"] or []),
                         hit=any(h), post_rate=sum(h) / len(h),
                         ctl_hit=any(c), ctl_post_rate=sum(c) / len(c),
                         delay=next((i for i, x in enumerate(h) if x), None)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = summary()
    agg = dict(hit=("hit", "mean"), ctl_hit=("ctl_hit", "mean"), post_rate=("post_rate", "mean"),
               ctl_post_rate=("ctl_post_rate", "mean"))
    print(df.groupby(["cause", "severity"]).agg(**agg).round(3).to_string())
    print()
    print(df.groupby(["cause", "severity", "tier"], dropna=False).agg(**agg).round(3).to_string())
    print()
    pf = df[df.cause != "concept"].groupby(["cause", "severity", "feature"]).agg(**agg)
    print(pf.round(3).to_string())
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/results/detection_by_severity.csv", index=False)
    pf.round(3).to_csv("outputs/results/detection_per_feature.csv")