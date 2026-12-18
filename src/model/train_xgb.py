# churn model

import pandas as pd
import yaml
import joblib
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

with open(ROOT / "config/dataset.yaml") as f:
    cfg = yaml.safe_load(f)

train = pd.read_csv(ROOT / "data/pools/train.csv")
tuning = pd.read_csv(ROOT / "data/pools/tuning.csv")

target = cfg["target"]

X_train = train.drop(columns=[target])
y_train = train[target]

X_tuning = tuning.drop(columns=[target])
y_tuning = tuning[target]

X_train = pd.get_dummies(X_train)
X_tuning = pd.get_dummies(X_tuning)

X_tuning = X_tuning.reindex(
    columns=X_train.columns, fill_value=0
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_tuning)
prob = model.predict_proba(X_tuning)[:, 1]

print("Accuracy:", accuracy_score(y_tuning, pred))
print("ROC-AUC:", roc_auc_score(y_tuning, prob))

output = ROOT / "outputs/models"
output.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {"model": model, "features": list(X_train.columns)},
    output / "xgb_model.pkl"
)

print("Model saved successfully!")
