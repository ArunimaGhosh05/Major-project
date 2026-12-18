# SHAP, high/low tier file (A needs this)
import joblib
import pandas as pd
import shap
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

saved = joblib.load(ROOT / "outputs/models/xgb_model.pkl")
model = saved["model"]
features = saved["features"]

train = pd.read_csv(ROOT / "data/pools/train.csv")
X = pd.get_dummies(train.drop(columns=["churn_value"]))
X = X.reindex(columns=features, fill_value=0)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

ds = yaml.safe_load(open(ROOT / "config/dataset.yaml"))
orig = ds["numeric"] + ds["categorical"]

groups = {}
for f in orig:
    cols = [i for i, c in enumerate(features) if c == f or c.startswith(f + "_")]
    groups[f] = cols

used = [i for v in groups.values() for i in v]
assert sorted(used) == list(range(len(features))), "a dummy column is unmapped or mapped twice"

rows = []
for f, cols in groups.items():
    per_sample = shap_values[:, cols].sum(axis=1)
    rows.append({
        "feature": f,
        "mean_abs_shap": float(abs(per_sample).mean())
    })

imp = pd.DataFrame(rows).sort_values(
    "mean_abs_shap", ascending=False
).reset_index(drop=True)

imp["rank"] = imp.index + 1
imp["tier"] = "mid"
imp.loc[:3, "tier"] = "high"
imp.loc[len(imp) - 4:, "tier"] = "low"

output = ROOT / "outputs"
output.mkdir(exist_ok=True)

imp.to_csv(output / "shap_tiers.csv", index=False)
print(imp)