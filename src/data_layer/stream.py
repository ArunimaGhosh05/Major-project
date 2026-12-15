import numpy as np

def build_stream(pool, n_batches, batch_size, rng, numeric):
    """Each batch: batch_size rows WITHOUT replacement inside the batch.
    Across batches rows can repeat (pool is small). Report as a limit."""
    batches = []
    for _ in range(n_batches):
        idx = rng.choice(len(pool), size=batch_size, replace=False)
        b = pool.iloc[idx].reset_index(drop=True).copy()
        b[numeric] = b[numeric].astype(float)
        batches.append(b)
    return batches