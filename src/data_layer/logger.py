import json
from pathlib import Path

from src.common.schema import validate_run, validate_batch
from src.common.schema import validate_report


def make_run_record(run_id, seed, cfg, exp, tier=None, pool="monitoring"):
    """cfg=None means control run. Ground truth lives here, detectors never see it."""
    is_control = cfg is None or cfg.get("cause") == "none"
    cfg = cfg or {}
    return {
        "run_id": run_id,
        "seed": seed,
        "is_control": is_control,
        "cause": "none" if is_control else cfg["cause"],
        "severity": None if is_control else cfg["severity"],
        "features": [] if is_control else cfg.get("features", []),
        "tier": tier,
        "segment": None if is_control else cfg.get("segment"),
        "dq_mode": None if is_control else cfg.get("dq_mode"),
        "direction": None if is_control else cfg.get("direction", 1),
        "n_batches": exp["n_batches"],
        "batch_size": exp["batch_size"],
        "onset": exp["onset"],
        "pool": pool,
    }


def make_batch_record(i, drifted, strength, info):
    return {
        "batch": i,
        "drifted": bool(drifted),
        "strength": float(strength),
        "n_rows_in_mask": int(info["n_rows_in_mask"]),
        "label_changed": bool(info["label_changed"]),
    }


def _dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def write_run(run, batch_records, exp):
    validate_run(run)
    for r in batch_records:
        validate_batch(r)
    _dump(run, Path(exp["paths"]["runs"]) / f"run_{run['run_id']}.json")
    _dump(batch_records, Path(exp["paths"]["batches"]) / f"run_{run['run_id']}.json")

def write_reports(reports, exp):
    """All batch reports of one run go in one file: a list of 40 reports.
    Same layout as runs/ and batches/: one file per run."""
    for rep in reports:
        validate_report(rep)
    run_id = reports[0]["run_id"]
    _dump(reports, Path(exp["paths"]["reports"]) / f"run_{run_id}.json")