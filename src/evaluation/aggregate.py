import math
from pathlib import Path

import pandas as pd

OUT = Path("outputs/results")
df = pd.read_csv(OUT / "detection_by_severity.csv")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def table(keys):
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        n, k = len(g), int(g.hit.sum())
        lo, hi = wilson(k, n)
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                         n=n, hit=round(k / n, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                         ctl_hit=round(g.ctl_hit.mean(), 3),
                         post_rate=round(g.post_rate.mean(), 3),
                         ctl_post_rate=round(g.ctl_post_rate.mean(), 3),
                         median_delay=g.delay.median()))
    return pd.DataFrame(rows)


pooled = table(["cause", "severity", "tier"])
pooled.to_csv(OUT / "pooled_ci.csv", index=False)
print("POOLED (headline). concept: hit = any feature flagged\n")
print(pooled.to_string(index=False))

pf = table(["cause", "severity", "feature"])
pf = pf[pf.cause != "concept"]
pf.to_csv(OUT / "per_feature_indicative.csv", index=False)
print("\nPER FEATURE (indicative only, n is 2 to 3 runs)\n")
print(pf.to_string(index=False))