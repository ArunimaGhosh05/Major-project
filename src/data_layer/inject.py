
from dataclasses import dataclass
import numpy as np
from .segments import segment_mask

import yaml
from pathlib import Path

PARAMS = {
    "covariate": {
        "delta_sigma": {"low": 0.5, "high": 1.5},
        "cat_move_frac": {"low": 0.15, "high": 0.40},
    },
    "segment": {
        "delta_sigma": {"low": 0.5, "high": 1.5},  # frozen copy of the old covariate values
        "cat_move_frac": {"low": 0.15, "high": 0.40},
    },
    "data_quality": {
        "missing_frac": {"low": 0.10, "high": 0.40},
        "scale_factor": {"low": 1.5, "high": 3.0},
    },
    "concept": {
        "flip_p": {"low": 0.15, "high": 0.40},
    },
}

INTEGER_COLS = {"tenure_months"}  # valid-value constraint: whole months
def _round_int(x, rng):
    """Round to whole numbers without losing the average shift."""
    fl = np.floor(x)
    return fl + (rng.random(len(x)) < (x - fl))

# Calibrated low-severity values (written by experiments/01b_calibrate_severity.py)
_p = Path("config/severity.yaml")
if _p.exists():
    for cause, knobs in yaml.safe_load(_p.read_text()).items():
        for k, v in knobs.items():
            PARAMS[cause][k]["low"] = v


@dataclass
class RefStats:
    numeric: list
    categorical: list
    target: str
    num_std: dict      # reference std per numeric feature
    cat_rare: dict     # rarest category per categorical feature
    segments: dict     # name -> {col, value}

    @classmethod
    def from_pool(cls, train, ds):
        return cls(
            numeric=ds["numeric"],
            categorical=ds["categorical"],
            target=ds["target"],
            num_std={f: float(train[f].std()) for f in ds["numeric"]},
            cat_rare={
                f: train[f].value_counts().idxmin()
                for f in ds["categorical"]
            },
            segments=ds["segments"],
        )


def inject(batch, cfg, strength, ref, rng):
    """cfg keys: cause (data_quality|covariate|segment|concept|none),
    features (list), severity (low|high), segment {name,size_frac},
    dq_mode (missing|scale), direction (+1|-1), target_category.
    Returns (new_batch, info). Never edits the input batch."""

    out = batch.copy()
    info = {"n_rows_in_mask": 0, "label_changed": False}

    if cfg is None or cfg["cause"] == "none" or strength <= 0:
        return out, info

    cause, sev, n = cfg["cause"], cfg["severity"], len(out)

    if cause in ("segment", "concept"):
        seg = cfg["segment"]
        mask = segment_mask(
            out, ref.segments[seg["name"]], seg["size_frac"], rng
        )
    else:
        mask = np.ones(n, dtype=bool)

    idx = np.flatnonzero(mask)
    info["n_rows_in_mask"] = int(len(idx))

    if cause in ("covariate", "segment"):
        for f in cfg["features"]:
            if f in ref.numeric:
                d = (
                    PARAMS[cause]["delta_sigma"][sev]
                    * strength
                    * cfg.get("direction", 1)
                )
                out.loc[idx, f] = (
                    out.loc[idx, f] + d * ref.num_std[f]
                ).clip(lower=0)

                # NEW: Keep integer columns as whole numbers after shifting
                if f in INTEGER_COLS:
                 out.loc[idx, f] = _round_int(out.loc[idx, f].to_numpy(), rng)

            else:
                q = PARAMS[cause]["cat_move_frac"][sev] * strength
                move = idx[rng.random(len(idx)) < q]
                out.loc[move, f] = cfg.get(
                    "target_category", ref.cat_rare[f]
                )

    elif cause == "data_quality":
        for f in cfg["features"]:
            if cfg.get("dq_mode", "missing") == "missing":
                q = PARAMS["data_quality"]["missing_frac"][sev] * strength
                hit = idx[rng.random(len(idx)) < q]
                out.loc[hit, f] = np.nan

            else:  # scale (numeric only)
                factor = (
                    1
                    + (
                        PARAMS["data_quality"]["scale_factor"][sev] - 1
                    ) * strength
                )
                out.loc[idx, f] = out.loc[idx, f] * factor

                # NEW: Keep integer columns as whole numbers after scaling
                if f in INTEGER_COLS:
                    out.loc[idx, f] = out.loc[idx, f].round()

    elif cause == "concept":  # features untouched, only labels flip
        p = PARAMS["concept"]["flip_p"][sev] * strength
        flip = idx[rng.random(len(idx)) < p]
        out.loc[flip, ref.target] = 1 - out.loc[flip, ref.target]
        info["label_changed"] = True

    return out, info


# Numeric shifts are clipped at 0 (valid-value constraint: tenure and
# charges cannot be negative). No upper bound.
