import numpy as np

def segment_mask(df, seg_def, size_frac, rng):
    """Boolean mask covering exactly round(size_frac * len(df)) rows,
    all rows inside the slice. size_frac >= 1 -> whole batch."""
    n = len(df)
    if size_frac >= 1.0:
        return np.ones(n, dtype=bool)
    k = int(round(size_frac * n))
    in_slice = np.flatnonzero((df[seg_def["col"]] == seg_def["value"]).to_numpy())
    if len(in_slice) < k:
        raise ValueError(f"slice has {len(in_slice)} rows, need {k}")
    chosen = rng.choice(in_slice, size=k, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask
