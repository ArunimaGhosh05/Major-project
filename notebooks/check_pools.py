import pandas as pd, yaml
from scipy.stats import ks_2samp, chi2_contingency

ds = yaml.safe_load(open("config/dataset.yaml"))
tr = pd.read_csv("data/pools/train.csv")
mo = pd.read_csv("data/pools/monitoring.csv")

rows = []
for f in ds["numeric"]:
    p = ks_2samp(tr[f].dropna(), mo[f].dropna()).pvalue
    rows.append((f, "KS", round(p, 4)))
for f in ds["categorical"]:
    t = pd.concat([tr[f].value_counts(), mo[f].value_counts()], axis=1).fillna(0)
    rows.append((f, "chi2", round(chi2_contingency(t)[1], 4)))

print(pd.DataFrame(rows, columns=["feature", "test", "p"]).sort_values("p").to_string(index=False))