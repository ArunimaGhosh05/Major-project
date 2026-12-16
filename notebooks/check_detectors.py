import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml
from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.detectors.psi import make_edges, bin_props, psi
from src.detectors.ks import ks_test
from src.detectors.categorical import ref_props, chi2_test

exp = yaml.safe_load(open("config/experiment.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
train = pd.read_csv("data/pools/train.csv")
mon = pd.read_csv("data/pools/monitoring.csv")
ref = RefStats.from_pool(train, ds)

stream = build_stream(mon, exp["n_batches"], exp["batch_size"],
                      make_rng("stream", 0), ds["numeric"])
clean = stream[0]
shift_num, _ = inject(clean, {"cause": "covariate", "severity": "high",
                              "features": ["tenure_months"], "direction": 1},
                      1.0, ref, make_rng("t", 1))
shift_cat, _ = inject(clean, {"cause": "covariate", "severity": "high",
                              "features": ["contract"]},
                      1.0, ref, make_rng("t", 2))

f = "tenure_months"
edges = make_edges(train[f], det["psi_bins"])
rp = bin_props(train[f], edges)
for name, b in [("clean", clean), ("shifted", shift_num)]:
    print(f"{f} {name}: PSI={psi(rp, b[f], edges):.3f}  KS p={ks_test(train[f], b[f])[1]:.4g}")

cp = ref_props(train["contract"])
for name, b in [("clean", clean), ("shifted", shift_cat)]:
    print(f"contract {name}: chi2 p={chi2_test(cp, b['contract'])[1]:.4g}")