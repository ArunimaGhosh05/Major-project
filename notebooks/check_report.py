import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml
from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats
from src.detectors.report import Reference, build_report

exp = yaml.safe_load(open("config/experiment.yaml"))
det = yaml.safe_load(open("config/detectors.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
train = pd.read_csv("data/pools/train.csv")
mon = pd.read_csv("data/pools/monitoring.csv")
rs = RefStats.from_pool(train, ds)
ref = Reference(train, ds, det)

clean = build_stream(mon, 1, exp["batch_size"], make_rng("stream", 0), ds["numeric"])[0]
shifted, _ = inject(clean, {"cause": "covariate", "severity": "high",
                            "features": ["tenure_months"], "direction": 1},
                    1.0, rs, make_rng("t", 1))
for name, b in [("clean", clean), ("shifted", shifted)]:
    r = build_report("check", 0, b, ref, det)
    print(name, r["flagged_features"], len(r["features"]), "records")

from src.data_layer.logger import write_reports
write_reports([r], exp)

miss, _ = inject(clean, {"cause": "data_quality", "severity": "low",
                         "features": ["monthly_charges"], "dq_mode": "missing"},
                 1.0, rs, make_rng("t", 3))
rm = build_report("check", 0, miss, ref, det)
print("missing", rm["flagged_features"])