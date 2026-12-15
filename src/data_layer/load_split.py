import re, yaml, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def snake(c): return re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_")

def load_clean(cfg):
    df = pd.read_csv(cfg["raw_path"])
    df.columns = [snake(c) for c in df.columns]
    df = df.drop(columns=[c for c in cfg["drop_cols"] if c in df.columns])
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0)
    return df

def make_pools(cfg, out_dir="data/pools"):
    df = load_clean(cfg)
    y, seed, p = df[cfg["target"]], cfg["split_seed"], cfg["pools"]
    train, rest = train_test_split(df, train_size=p["train"], stratify=y, random_state=seed)
    tuning, mon = train_test_split(
        rest, train_size=p["tuning"]/(p["tuning"]+p["monitoring"]),
        stratify=rest[cfg["target"]], random_state=seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train), ("tuning", tuning), ("monitoring", mon)]:
        d.reset_index(drop=True).to_csv(f"{out_dir}/{name}.csv", index=False)
        print(name, len(d), round(d[cfg["target"]].mean(), 3))

if __name__ == "__main__":
    make_pools(yaml.safe_load(open("config/dataset.yaml")))
