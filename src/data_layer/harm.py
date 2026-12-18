"""Harm per injected run: AUC drop on post-onset batches (pooled).
Rebuilds streams and injections with the same seeds as 02_main_grid.py.
Needs outputs/models/xgb_model.pkl (B) and the 280 final runs.
Run from project root: python src/data_layer/harm.py"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.common.seed import make_rng
from src.data_layer.stream import build_stream
from src.data_layer.inject import inject, RefStats

MODEL_PATH = "outputs/models/xgb_model.pkl"

exp = yaml.safe_load(open("config/experiment.yaml"))
ds = yaml.safe_load(open("config/dataset.yaml"))
numeric, target = ds["numeric"], ds["target"]
onset, tau = exp["onset"], exp["tau_delta_auc"]
runs_dir = Path(exp["paths"]["runs"])
batches_dir = Path(exp["paths"]["batches"])

saved = joblib.load(MODEL_PATH)
model, features = saved["model"], saved["features"]

train = pd.read_csv(f"{exp['paths']['pools']}/train.csv")
mon = pd.read_csv(f"{exp['paths']['pools']}/monitoring.csv")
ref = RefStats.from_pool(train, ds)


def auc_of(batches):
    """Pool batches, encode like B's train_xgb.py, return AUC."""
    big = pd.concat(batches, ignore_index=True)
    X = pd.get_dummies(big.drop(columns=[target]))
    X = X.reindex(columns=features, fill_value=0)
    return roc_auc_score(big[target], model.predict_proba(X)[:, 1])


streams, clean_auc = {}, {}


def get_stream(seed):
    if seed not in streams:
        streams[seed] = build_stream(mon, exp["n_batches"], exp["batch_size"],
                                     make_rng("stream", seed), numeric)
        clean_auc[seed] = auc_of(streams[seed][onset:])
    return streams[seed]


rows = []
for f in sorted(runs_dir.glob("run_*sev*_inj.json")):
    run = json.load(open(f))
    seed = run["seed"]
    stream = get_stream(seed)
    name = run["run_id"].rsplit("_s", 1)[0]
    cfg = {"cause": run["cause"], "severity": run["severity"],
           "features": run["features"], "segment": run["segment"],
           "dq_mode": run["dq_mode"], "direction": run["direction"]}
    recs = json.load(open(batches_dir / f.name))

    drifted = []
    for i in range(onset, len(stream)):
        nb, info = inject(stream[i], cfg, 1.0, ref, make_rng("inject", name, seed, i))
        assert info["n_rows_in_mask"] == recs[i]["n_rows_in_mask"], (
            f"rebuild differs from log: {run['run_id']} batch {i}. "
            "Check config/severity.yaml and seeds.")
        drifted.append(nb)

    auc_d = auc_of(drifted)
    auc_c = clean_auc[seed]
    delta = auc_c - auc_d
    rows.append(dict(run_id=run["run_id"], cause=run["cause"], severity=run["severity"],
                     tier=run["tier"], seed=seed, feature=",".join(run["features"]),
                     auc_clean=round(auc_c, 4), auc_drifted=round(auc_d, 4),
                     delta_auc=round(delta, 4), harmful=bool(delta >= tau)))

df = pd.DataFrame(rows)
out = Path("outputs/results")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "harm.csv", index=False)
print(f"{len(df)} injected runs. tau = {tau}")

print("\nHarm by cause and severity")
print(df.groupby(["cause", "severity"]).agg(
    n=("run_id", "size"), mean_delta=("delta_auc", "mean"),
    harmful_share=("harmful", "mean")).round(3).to_string())

det_path = out / "detection_by_severity.csv"
if det_path.exists():
    det = pd.read_csv(det_path)
    det["tier"] = det.tier.fillna("none")
    m = df.copy()
    m["tier"] = m.tier.fillna("none")
    m = m.merge(det[["cause", "severity", "tier", "seed", "hit"]],
                on=["cause", "severity", "tier", "seed"], how="left")
    nc = m[m.cause != "concept"].copy()
    nc["silent"] = nc.harmful & ~nc.hit.astype(bool)
    print("\nHarmful runs, and how many the detector missed (non-concept)")
    print(nc.groupby(["cause", "severity"]).agg(
        harmful=("harmful", "sum"), harmful_missed=("silent", "sum")).to_string())
    print("\nConcept: no feature signal exists, so every harmful concept run is silent.")