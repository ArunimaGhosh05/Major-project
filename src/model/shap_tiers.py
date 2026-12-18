# SHAP, high/low tier file (A needs this)
import joblib
import pandas as pd
import shap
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

importance = pd.DataFrame({
    "feature": features,
    "importance": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "importance", ascending=False
)

importance["tier"] = pd.qcut(
    importance["importance"].rank(method="first"),
    q=3,
    labels=["Low", "Medium", "High"]
)

output = ROOT / "outputs"
output.mkdir(exist_ok=True)

importance.to_csv(output / "shap_importance.csv", index=False)

print(importance)
print("\nSHAP analysis completed!")