"""Tests for the VaR backtest and its statistical tests."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from risk_engine.backtest import (
    christoffersen_ind, kupiec_pof, run_backtest, summarize, traffic_light,
)
from risk_engine.config import load_config
from risk_engine.data import MarketData, build_market_data


# --------------------------------------------------------------------------- #
# Kupiec
# --------------------------------------------------------------------------- #
def test_kupiec_zero_when_breaches_equal_expected():
    lr, p = kupiec_pof(1000, 10, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-10)
    assert p == pytest.approx(1.0)


def test_kupiec_hand_calculation():
    # n = 250, x = 5, p = 0.01, written out term by term:
    # LR = -2 [ 245 ln(0.99) + 5 ln(0.01) - 245 ln(0.98) - 5 ln(0.02) ] = 1.9568
    hand = -2 * (245 * math.log(0.99) + 5 * math.log(0.01)
                 - 245 * math.log(0.98) - 5 * math.log(0.02))
    lr, p = kupiec_pof(250, 5, 0.01)
    assert lr == pytest.approx(hand, rel=1e-12)
    assert lr == pytest.approx(1.9568, abs=1e-4)
    assert p == pytest.approx(0.1619, abs=1e-3)  # chi-square(1) tail of 1.9568


def test_kupiec_zero_breaches_is_safe():
    lr, p = kupiec_pof(250, 0, 0.01)
    assert lr == pytest.approx(-2 * 250 * math.log(0.99))
    assert np.isfinite(lr) and 0 < p < 1


# --------------------------------------------------------------------------- #
# Christoffersen
# --------------------------------------------------------------------------- #
def test_christoffersen_zero_when_no_clustering():
    # Transitions: n00=4, n01=2, n10=2, n11=1 -> pi01 = pi11 = pi = 1/3 -> LR = 0
    lr, p = christoffersen_ind(np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0]))
    assert lr == pytest.approx(0.0, abs=1e-12)


def test_christoffersen_hand_calculation():
    # 0,0,0,0,1,1,1,0,0,0 -> n00=5, n01=1, n10=1, n11=2; pi01=1/6, pi11=2/3, pi=1/3
    hand = -2 * (6 * math.log(2 / 3) + 3 * math.log(1 / 3)
                 - (5 * math.log(5 / 6) + math.log(1 / 6) + math.log(1 / 3) + 2 * math.log(2 / 3)))
    lr, _ = christoffersen_ind(np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 0]))
    assert lr == pytest.approx(hand, rel=1e-12)


def test_christoffersen_detects_clusters():
    spread = np.zeros(1000, dtype=int)
    spread[::100] = 1                      # 10 isolated breaches
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1                 # 10 breaches in a row
    assert christoffersen_ind(spread)[1] > 0.5
    assert christoffersen_ind(clustered)[1] < 1e-6
    assert christoffersen_ind(np.zeros(500, dtype=int))[0] == 0.0  # no breaches: safe


def test_traffic_light_zones():
    assert [traffic_light(k) for k in (0, 4, 5, 9, 10, 30)] == [
        "green", "green", "yellow", "yellow", "red", "red"]


# --------------------------------------------------------------------------- #
# Backtest loop (simulated market, short window for speed)
# --------------------------------------------------------------------------- #
def _sim(cfg, n=200):
    rng = np.random.default_rng(cfg["seed"])
    r = rng.normal(0, [0.01, 0.015, 0.025], size=(n, 3))
    prices = pd.DataFrame(np.array([500.0, 200.0, 100.0]) * np.exp(np.cumsum(r, axis=0)),
                          index=pd.bdate_range("2020-01-01", periods=n),
                          columns=["SPY", "AAPL", "NVDA"])
    return build_market_data(prices, cfg)


@pytest.fixture(scope="module")
def small():
    cfg = copy.deepcopy(load_config())
    cfg["data"]["min_rows"] = 100
    cfg["var"]["window"] = 60
    md = _sim(cfg)
    return cfg, md, run_backtest(md, cfg)


def test_forecast_uses_previous_close(small):
    cfg, md, bt = small
    dates = md.prices.index
    assert (bt["forecast_date"] < bt.index).all()
    # forecast_date is exactly the trading day before the P&L day
    pos = dates.get_indexer(bt.index)
    assert (dates[pos - 1] == bt["forecast_date"]).all()
    assert bt.index[0] == dates[cfg["var"]["window"]]  # first P&L day after a full window


def test_no_look_ahead(small):
    """Scrambling all data after day k must not change any forecast made at or before k."""
    cfg, md, bt = small
    k = md.prices.index[100]
    poisoned = MarketData(*(getattr(md, f).copy() for f in ("prices", "returns", "vols", "vol_changes")))
    after = poisoned.prices.index > k
    poisoned.prices.loc[after] *= 3.0
    poisoned.returns.loc[after] += 0.5
    poisoned.vols.loc[after] *= 4.0
    poisoned.vol_changes.loc[after] += 1.0
    bt2 = run_backtest(poisoned, cfg)
    early = bt["forecast_date"] <= k
    for col in ("hist_var", "param_var", "hist_es", "param_es"):
        np.testing.assert_array_equal(bt.loc[early, col], bt2.loc[early, col])


def test_rebalance_schedule(small):
    cfg, _, bt = small
    reb = cfg["book"]["rebalance_days"]
    assert bt["book_age"].max() == reb - 1
    assert bt["book_age"].iloc[0] == 0
    # The book struck on a rebalance day starts earning P&L the following day.
    restarts = bt.index[bt["book_age"] == 0][1:]
    assert all(bt.loc[d, "book_struck"] == bt.loc[d, "forecast_date"] for d in restarts)


def test_summary_counts(small):
    cfg, _, bt = small
    s = summarize(bt, cfg)
    assert s["n_obs"] == len(bt)
    for m, col in (("historical", "hist_breach"), ("parametric", "param_breach")):
        assert s[m]["breaches"] == bt[col].sum()
        assert s[m]["expected"] == pytest.approx(0.01 * len(bt), abs=0.01)
