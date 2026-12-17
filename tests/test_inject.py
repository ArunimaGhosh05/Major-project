import yaml, numpy as np, pandas as pd
from src.common.seed import make_rng
from src.data_layer.inject import inject, RefStats
from src.data_layer.stream import build_stream

DS = yaml.safe_load(open("config/dataset.yaml"))
TRAIN = pd.read_csv("data/pools/train.csv")
MON = pd.read_csv("data/pools/monitoring.csv")
REF = RefStats.from_pool(TRAIN, DS)
FEATS = DS["numeric"] + DS["categorical"]

def batch(seed=0):
    return build_stream(MON, 1, 500, make_rng("t", seed), DS["numeric"])[0]

COV = {"cause": "covariate", "features": ["monthly_charges"], "severity": "high"}

def test_strength_zero_is_noop():
    b = batch()
    out, _ = inject(b, COV, 0.0, REF, make_rng("i", 0))
    pd.testing.assert_frame_equal(out, b)

def test_same_seed_same_output():
    b = batch()
    o1, _ = inject(b, COV, 1.0, REF, make_rng("i", 1))
    o2, _ = inject(b, COV, 1.0, REF, make_rng("i", 1))
    pd.testing.assert_frame_equal(o1, o2)

def test_covariate_shifts_mean_by_delta_sigma():
    b = batch()
    out, _ = inject(b, COV, 1.0, REF, make_rng("i", 2))
    shift = out["monthly_charges"].mean() - b["monthly_charges"].mean()
    assert abs(shift - 1.5 * REF.num_std["monthly_charges"]) < 1e-6

def test_segment_size_exact():
    cfg = {"cause": "segment", "features": ["monthly_charges"], "severity": "high",
           "segment": {"name": "contract_mtm", "size_frac": 0.25}}
    b = batch()
    out, info = inject(b, cfg, 1.0, REF, make_rng("i", 3))
    assert info["n_rows_in_mask"] == 125
    assert (out["monthly_charges"] != b["monthly_charges"]).sum() == 125
    assert (b.loc[out["monthly_charges"] != b["monthly_charges"], "contract"] == "Month-to-month").all()

def test_concept_changes_labels_only():
    cfg = {"cause": "concept", "features": [], "severity": "high",
           "segment": {"name": "contract_mtm", "size_frac": 0.25}}
    b = batch()
    out, info = inject(b, cfg, 1.0, REF, make_rng("i", 4))
    pd.testing.assert_frame_equal(out[FEATS], b[FEATS])
    changed = (out[DS["target"]] != b[DS["target"]]).sum()
    assert 0 < changed <= 125 and info["label_changed"]

def test_data_quality_makes_missing():
    cfg = {"cause": "data_quality", "features": ["tenure_months"], "severity": "high"}
    b = batch()
    out, _ = inject(b, cfg, 1.0, REF, make_rng("i", 5))
    assert out["tenure_months"].isna().sum() > 0

def test_segment_params_independent_of_covariate():
    from src.data_layer.inject import PARAMS
    assert PARAMS["segment"]["delta_sigma"]["high"] == PARAMS["covariate"]["delta_sigma"]["high"]
    assert PARAMS["segment"]["delta_sigma"]["low"] == 0.5   # frozen, must not follow calibration

def test_segment_low_shift_uses_segment_params():
    cfg = {"cause": "segment", "features": ["monthly_charges"], "severity": "low",
           "segment": {"name": "contract_mtm", "size_frac": 0.25}}
    b = batch()
    out, _ = inject(b, cfg, 1.0, REF, make_rng("i", 6))
    moved = out["monthly_charges"] != b["monthly_charges"]
    shift = (out.loc[moved, "monthly_charges"] - b.loc[moved, "monthly_charges"]).mean()
    assert abs(shift - 0.5 * REF.num_std["monthly_charges"]) < 1e-6    