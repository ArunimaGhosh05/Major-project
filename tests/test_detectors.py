import json

import numpy as np
import pandas as pd
import pytest

from src.common.schema import REPORT_KEYS, validate_report
from src.detectors.report import Reference, build_report

DS = {"numeric": ["x", "y"], "categorical": ["c"]}
DET = {"psi_bins": 10, "psi_alert": 0.2, "ks_alpha": 0.001,
       "bonferroni": True, "missing_alert": 0.05}


def make_data(n, rng, shift=0.0, cat_p=(0.5, 0.3, 0.2)):
    return pd.DataFrame({
        "x": rng.normal(50 + shift, 10, n),
        "y": rng.normal(0, 1, n),
        "c": rng.choice(["a", "b", "c"], size=n, p=cat_p),
    })


@pytest.fixture(scope="module")
def ref():
    return Reference(make_data(3000, np.random.default_rng(0)), DS, DET)


def test_clean_batches_are_quiet(ref):
    rng = np.random.default_rng(1)
    for i in range(5):
        rep = build_report("t", i, make_data(500, rng), ref, DET)
        assert rep["flagged_features"] == []


def test_numeric_shift_fires_on_right_feature(ref):
    b = make_data(500, np.random.default_rng(2), shift=15)  # 1.5 std
    assert build_report("t", 0, b, ref, DET)["flagged_features"] == ["x"]


def test_categorical_reweight_fires(ref):
    b = make_data(500, np.random.default_rng(3), cat_p=(0.2, 0.3, 0.5))
    assert build_report("t", 0, b, ref, DET)["flagged_features"] == ["c"]


def test_missing_flag_follows_config(ref):
    b = make_data(500, np.random.default_rng(4))
    b.loc[b.sample(frac=0.10, random_state=0).index, "x"] = np.nan
    assert build_report("t", 0, b, ref, DET)["flagged_features"] == ["x"]
    det_off = {k: v for k, v in DET.items() if k != "missing_alert"}
    assert build_report("t", 0, b, ref, det_off)["flagged_features"] == []


def test_report_matches_schema_and_has_no_cause(ref):
    rep = build_report("t", 0, make_data(500, np.random.default_rng(5)), ref, DET)
    validate_report(rep)
    assert set(rep) == set(REPORT_KEYS)
    assert "cause" not in json.dumps(rep).lower()
    assert len(rep["features"]) == 5  # 2 numeric x 2 methods + 1 categorical


def test_bonferroni_changes_threshold(ref):
    b = make_data(500, np.random.default_rng(6))
    on = build_report("t", 0, b, ref, DET, bonferroni=True)
    off = build_report("t", 0, b, ref, DET, bonferroni=False)
    ks_on = next(r for r in on["features"] if r["method"] == "KS")["threshold"]
    ks_off = next(r for r in off["features"] if r["method"] == "KS")["threshold"]
    assert ks_on == pytest.approx(0.001 / 3)  # 3 tests: 2 numeric + 1 categorical
    assert ks_off == 0.001