"""Tables and figures from outputs/results CSVs.
Run from project root: python experiments/06_make_tables_figs.py"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("outputs/results")
F = Path("outputs/figures")
F.mkdir(parents=True, exist_ok=True)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# Table II + Fig 1: cause x severity, pooled over tier
df = pd.read_csv(R / "detection_by_severity.csv")
rows = []
for (cause, sev), g in df.groupby(["cause", "severity"]):
    n, k = len(g), int(g.hit.sum())
    lo, hi = wilson(k, n)
    rows.append(dict(cause=cause, severity=sev, n=n, hit=k / n, ci_lo=lo, ci_hi=hi,
                     ctl_hit=g.ctl_hit.mean(), post_rate=g.post_rate.mean(),
                     ctl_post_rate=g.ctl_post_rate.mean(), median_delay=g.delay.median()))
t2 = pd.DataFrame(rows).round(3)
t2.to_csv(F / "table2_detection.csv", index=False)
print("TABLE II\n", t2.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 3.5))
causes = ["covariate", "data_quality", "segment"]
w = 0.35
for j, sev in enumerate(["low", "high"]):
    s = t2[(t2.severity == sev) & t2.cause.isin(causes)].set_index("cause").loc[causes]
    xs = [i + (j - 0.5) * w for i in range(len(causes))]
    ax.bar(xs, s.hit, w, label=sev,
           yerr=[s.hit - s.ci_lo, s.ci_hi - s.hit], capsize=3)
ax.set_xticks(range(len(causes)))
ax.set_xticklabels(causes)
ax.set_ylabel("injected-feature hit rate")
ax.set_ylim(0, 1.05)
ax.legend(title="severity")
fig.tight_layout()
fig.savefig(F / "fig1_severity.png", dpi=200)

# Fig 2: segment size sweep
sw = pd.read_csv(R / "segment_sweep.csv")
fig, ax = plt.subplots(figsize=(5, 3.5))
x = sw["size"] * 100
ax.errorbar(x, sw.hit, yerr=[sw.hit - sw.ci_lo.clip(lower=0), sw.ci_hi - sw.hit],
            marker="o", capsize=3, label="hit rate")
ax.plot(x, sw.post_rate, marker="s", label="post-onset share")
ax.set_xscale("log")
ax.set_xticks(x)
ax.set_xticklabels([f"{v:g}%" for v in x])
ax.set_xlabel("segment size (% of batch)")
ax.set_ylabel("rate")
ax.set_ylim(0, 1.05)
ax.legend()
fig.tight_layout()
fig.savefig(F / "fig2_segment_sweep.png", dpi=200)

# Table III + Fig 3: sensitivity
se = pd.read_csv(R / "sensitivity.csv")
se.to_csv(F / "table3_sensitivity.csv", index=False)
print("\nTABLE III\n", se.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(8, 3.5))
for bonf, g in se.groupby("bonferroni"):
    lab = "Bonferroni on" if bonf else "Bonferroni off"
    axs[0].plot(g.batch_size, g.hit, marker="o", label=lab)
    axs[1].plot(g.batch_size, g.ctl_any_alarm_pre, marker="o", label=lab)
axs[0].set_ylabel("hit rate (covariate, low)")
axs[1].set_ylabel("control any-alarm rate before onset")
for a in axs:
    a.set_xlabel("batch size")
    a.set_xticks([200, 500, 1000])
    a.set_ylim(0, 1.0)
    a.legend()
fig.tight_layout()
fig.savefig(F / "fig3_sensitivity.png", dpi=200)
print("\nfigures in", F)