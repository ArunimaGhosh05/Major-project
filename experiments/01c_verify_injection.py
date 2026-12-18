"""Does the injected change match the intended severity? No detector involved.
Run from project root:  python experiments/01c_verify_injection.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.common.seed import make_rng
from src.data_layer.inject import inject, RefStats, PARAMS
from src.detectors.ks import ks_test, corrected_alpha

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
numeric, categorical = ds["numeric"], ds["categorical"]
tiers = exp["shap_tiers"]
feats = tiers["high"] + tiers["low"]

P = exp["paths"]["pools"]
train = pd.read_csv(f"{P}/train.csv")
pool = pd.read_csv(f"{P}/tuning.csv")
pool[numeric] = pool[numeric].astype(float)
ref = RefStats.from_pool(train, ds)

# KS critical value for one batch vs the reference (same alpha the detector uses)
alpha = corrected_alpha(det["ks_alpha"], len(numeric) + len(categorical), det["bonferroni"])
d_crit = np.sqrt(-0.5 * np.log(alpha / 2)) * np.sqrt(1 / exp["batch_size"] + 1 / len(train))

rows = []
for sev in ("low", "high"):
    for f in feats:
        num = f in numeric
        for cause in ("covariate", "data_quality"):
            mode = ("scale" if num else "missing") if cause == "data_quality" else None
            for d in ((1, -1) if cause == "covariate" and num else (1,)):
                cfg = {"cause": cause, "severity": sev, "features": [f]}
                if cause == "covariate" and num:
                    cfg["direction"] = d
                if mode:
                    cfg["dq_mode"] = mode
                out, _ = inject(pool, cfg, 1.0, ref, make_rng("verify", sev, f, d))

                if cause == "covariate" and num:
                    want = PARAMS["covariate"]["delta_sigma"][sev] * d          # in sigma
                    got = (out[f].mean() - pool[f].mean()) / ref.num_std[f]
                elif cause == "covariate":
                    q = PARAMS["covariate"]["cat_move_frac"][sev]               # rows already in target can't move
                    want = q * (1 - (pool[f] == ref.cat_rare[f]).mean())
                    got = (out[f] != pool[f]).mean()
                elif mode == "scale":
                    want = PARAMS["data_quality"]["scale_factor"][sev]          # mean ratio
                    got = out[f].mean() / pool[f].mean()
                else:
                    want = PARAMS["data_quality"]["missing_frac"][sev]
                    got = out[f].isna().mean()

                D = ks_test(pool[f], out[f])[0] if num else np.nan
                rows.append(dict(sev=sev, cause=cause, feature=f, dir=d if num else 0,
                                 intended=want, realized=got,
                                 rows_changed=(out[f] != pool[f]).mean(),
                                 D_pop=D, D_over_crit=D / d_crit))

print(f"KS critical D for one batch: {d_crit:.4f}\n")
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv("outputs/results/injection_verification.csv", index=False)