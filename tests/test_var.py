"""Tests for historical and parametric VaR.

These use simulated normal returns (seed 42) so the expected answers are
known. Simulated data is used only inside tests, never for results.
"""

import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from risk_engine.book import Position, build_book
from risk_engine.config import load_config
from risk_engine.data import build_market_data
from risk_engine.var import compute_var, es_from_pnl, var_from_pnl

TICKERS = ["SPY", "AAPL", "NVDA"]


def _sim_market(n_days: int, cfg) -> "MarketData":  # noqa: F821
    cfg = copy.deepcopy(cfg)
    cfg["data"]["min_rows"] = 300  # the 1,000-row rule is for real data, not test fixtures
    rng = np.random.default_rng(cfg["seed"])
    daily_vol = np.array([0.01, 0.015, 0.025])
    corr = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.4], [0.5, 0.4, 1.0]])
    cov = corr * np.outer(daily_vol, daily_vol)
    r = rng.multivariate_normal(np.zeros(3), cov, size=n_days)
    prices = pd.DataFrame(
        np.array([500.0, 200.0, 100.0]) * np.exp(np.cumsum(r, axis=0)),
        index=pd.bdate_range("2015-01-01", periods=n_days),
        columns=TICKERS,
    )
    return build_market_data(prices, cfg)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    md = _sim_market(400, cfg)
    date = md.prices.index[-1]
    book = build_book(md.prices.loc[date], date, cfg)
    return cfg, md, date, book


def test_var_positive_and_es_at_least_var(setup):
    cfg, md, date, book = setup
    res = compute_var(book, md, date, 0, cfg)
    assert res.hist_var > 0 and res.param_var > 0
    # ES at the same confidence as VaR is the mean of losses beyond VaR, so >= VaR.
    assert res.hist_es_at_var_level >= res.hist_var
    assert res.hist_es > 0 and res.param_es > 0


def test_es_ge_var_property():
    """ES >= VaR at the same level for any P&L sample."""
    rng = np.random.default_rng(42)
    for _ in range(50):
        pnl = rng.standard_t(3, size=250) * 1000
        assert es_from_pnl(pnl, 0.99) >= var_from_pnl(pnl, 0.99)


def test_doubling_positions_doubles_var(setup):
    cfg, md, date, book = setup
    book2 = [replace(p, contracts=2 * p.contracts) for p in book]
    a = compute_var(book, md, date, 0, cfg)
    b = compute_var(book2, md, date, 0, cfg)
    assert b.hist_var == pytest.approx(2 * a.hist_var, rel=1e-10)
    assert b.param_var == pytest.approx(2 * a.param_var, rel=1e-10)
    assert b.hist_es == pytest.approx(2 * a.hist_es, rel=1e-10)


def test_linear_book_param_close_to_hist():
    """A deep in-the-money call behaves like stock (delta 1, no gamma or vega).

    With normal returns, delta-normal VaR should then match historical VaR.
    A long window (2,000 days) keeps sampling noise in the 1% quantile small.
    """
    cfg = copy.deepcopy(load_config())
    cfg["var"]["window"] = 2000
    md = _sim_market(2100, cfg)
    date = md.prices.index[-1]
    S = md.prices.loc[date, "SPY"]
    book = [Position("SPY", "call", 0.5 * S, 63, 10)]
    res = compute_var(book, md, date, 0, cfg)
    assert res.ratio_param_to_hist == pytest.approx(1.0, abs=0.05)


def test_no_future_data_used(setup):
    """VaR at a past date ignores everything after it."""
    cfg, md, _, _ = setup
    date = md.prices.index[300]
    book = build_book(md.prices.loc[date], date, cfg)
    full = compute_var(book, md, date, 0, cfg)
    cut = type(md)(*(getattr(md, f).loc[:date] for f in ("prices", "returns", "vols", "vol_changes")))
    trunc = compute_var(book, cut, date, 0, cfg)
    assert full.hist_var == trunc.hist_var and full.param_var == trunc.param_var
