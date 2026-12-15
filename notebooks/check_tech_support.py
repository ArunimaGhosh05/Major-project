import pandas as pd
tr = pd.read_csv("data/pools/train.csv")
mo = pd.read_csv("data/pools/monitoring.csv")
print(pd.concat([tr.tech_support.value_counts(normalize=True),
                 mo.tech_support.value_counts(normalize=True)],
                axis=1, keys=["train", "mon"]))