"""Tests for limit calibration and status thresholds."""

import copy

import pandas as pd
import pytest

from risk_engine.config import load_config
from risk_engine.limits import limit_table, status


def test_status_thresholds():
    assert status(0.79, 0.8) == "OK"
    assert status(0.80, 0.8) == "warning"
    assert status(1.00, 0.8) == "warning"
    assert status(1.01, 0.8) == "breach"


def test_limit_is_125_pct_of_median_and_breach_days_counted():
    cfg = load_config()
    hist = pd.DataFrame({"hist_var_99": [10.0, 20.0, 30.0, 40.0, 100.0]})
    t = limit_table(hist, pd.Series({"hist_var_99": 30.0}), cfg)
    r = t.loc["hist_var_99"]
    assert r["limit"] == pytest.approx(1.25 * 30.0)          # median is 30
    assert r["utilisation"] == pytest.approx(30.0 / 37.5)
    assert r["status"] == "warning"                           # exactly 80% is a warning
    assert r["breach_days"] == 2                              # 40 and 100 exceed 37.5


def test_override_replaces_rule():
    cfg = copy.deepcopy(load_config())
    cfg["limits"]["overrides"] = {"hist_var_99": 20.0}
    hist = pd.DataFrame({"hist_var_99": [10.0, 20.0, 30.0]})
    t = limit_table(hist, pd.Series({"hist_var_99": 25.0}), cfg)
    assert t.loc["hist_var_99", "limit"] == 20.0
    assert t.loc["hist_var_99", "status"] == "breach"
    assert t.loc["hist_var_99", "source"] == "override"
