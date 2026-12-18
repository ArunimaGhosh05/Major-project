# logs match frozen schema
import json
from pathlib import Path

import pytest
import yaml

exp = yaml.safe_load(open("config/experiment.yaml"))
RUNS = Path(exp["paths"]["runs"])
BATCHES = Path(exp["paths"]["batches"])
REPORTS = Path(exp["paths"]["reports"])
ONSET = exp["onset"]
MISS = yaml.safe_load(open("config/detectors.yaml"))["missing_alert"]

RUN_KEYS = {"run_id", "seed", "is_control", "cause", "severity", "features", "tier",
            "segment", "dq_mode", "direction", "n_batches", "batch_size", "onset", "pool"}
BATCH_KEYS = {"batch", "drifted", "strength", "n_rows_in_mask", "label_changed"}
REPORT_KEYS = {"run_id", "batch", "features", "flagged_features"}
FEAT_KEYS = {"feature", "type", "method", "score", "threshold", "p_value",
             "missing_frac", "drift_detected"}

files = sorted(RUNS.glob("run_*sev*.json"))
pytestmark = pytest.mark.skipif(not files, reason="no grid outputs on disk")


def load(p):
    return json.load(open(p, encoding="utf-8"))


def test_run_count():
    assert len(files) == 280


def test_inj_has_matching_ctl():
    for f in files:
        if f.name.endswith("_inj.json"):
            assert (RUNS / f.name.replace("_inj", "_ctl")).exists(), f.name


@pytest.mark.parametrize("f", files, ids=lambda f: f.stem)
def test_run_record(f):
    r = load(f)
    assert set(r) == RUN_KEYS
    assert r["n_batches"] == exp["n_batches"]
    assert r["batch_size"] == exp["batch_size"]
    assert r["onset"] == ONSET
    assert r["is_control"] == f.name.endswith("_ctl.json")


@pytest.mark.parametrize("f", files, ids=lambda f: f.stem)
def test_batches(f):
    b = load(BATCHES / f.name)
    assert len(b) == exp["n_batches"]
    for i, rec in enumerate(b):
        assert set(rec) == BATCH_KEYS
        assert rec["batch"] == i
        if f.name.endswith("_ctl.json"):
            assert rec["drifted"] is False
        else:
            assert rec["drifted"] == (i >= ONSET)


@pytest.mark.parametrize("f", files, ids=lambda f: f.stem)
def test_reports(f):
    rep = load(REPORTS / f.name)
    assert len(rep) == exp["n_batches"]
    for i, r in enumerate(rep):
        assert set(r) == REPORT_KEYS
        assert r["batch"] == i
        assert "cause" not in r
        for ft in r["features"]:
            assert set(ft) == FEAT_KEYS
        flagged = {ft["feature"] for ft in r["features"]
                   if ft["drift_detected"] or ft["missing_frac"] >= MISS}
        assert flagged == set(r["flagged_features"])