import hashlib
import numpy as np

def make_rng(*parts):
    """Same parts -> same random stream, on any computer.
    (Python's hash() changes each run, so use sha256.)"""
    key = "|".join(str(p) for p in parts)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed)
