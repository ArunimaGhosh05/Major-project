"""Frozen field lists for logs. B and C read these files, so do not rename keys."""

RUN_KEYS = [
    "run_id", "seed", "is_control", "cause", "severity", "features",
    "tier", "segment", "dq_mode", "direction",
    "n_batches", "batch_size", "onset", "pool",
]

BATCH_KEYS = ["batch", "drifted", "strength", "n_rows_in_mask", "label_changed"]


def _check(d, keys, name):
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError(f"{name} missing keys: {missing}")


def validate_run(run):
    _check(run, RUN_KEYS, "run")


def validate_batch(rec):
    _check(rec, BATCH_KEYS, "batch record")

REPORT_KEYS = ["run_id", "batch", "features", "flagged_features"]
FEATURE_KEYS = ["feature", "type", "method", "score", "threshold",
                "p_value", "missing_frac", "drift_detected"]


def validate_report(rep):
    _check(rep, REPORT_KEYS, "report")
    for rec in rep["features"]:
        _check(rec, FEATURE_KEYS, "feature record")