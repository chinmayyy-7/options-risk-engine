"""Tests for building, valuing and aggregating the option book."""

import numpy as np
import pandas as pd
import pytest

from risk_engine.book import book_greeks, build_book, position_values, value_book
from risk_engine.config import load_config
from risk_engine.pricing import bs_price

CFG = load_config()
SPOTS = pd.Series({"SPY": 500.0, "AAPL": 200.0, "NVDA": 100.0})
VOLS = pd.Series({"SPY": 0.15, "AAPL": 0.25, "NVDA": 0.50})


@pytest.fixture
def book():
    return build_book(SPOTS, pd.Timestamp("2025-01-02"), CFG)


def test_fifteen_positions(book):
    assert len(book) == 15
    for u in SPOTS.index:
        assert sum(p.underlying == u for p in book) == 5
    # Strikes follow moneyness x spot.
    spy = [p for p in book if p.underlying == "SPY"]
    assert sorted(p.strike for p in spy) == pytest.approx([450, 500, 500, 525, 550])


@pytest.mark.parametrize("vol_scale", [0.5, 1.0, 2.0])
def test_net_short_gamma_and_vega(book, vol_scale):
    g = book_greeks(book, SPOTS, VOLS * vol_scale, cfg=CFG)
    assert (g["dollar_gamma_1pct"] < 0).all()   # every underlying and the total
    assert (g["vega_per_vol_pt"] < 0).all()
    assert g.loc["Total", "theta_per_day"] > 0  # short options earn time decay


def test_value_matches_manual_sum(book):
    m = CFG["market"]
    manual = sum(
        float(bs_price(SPOTS[p.underlying], p.strike, p.expiry_days / 252,
                       m["risk_free_rate"], 0.0, VOLS[p.underlying], p.kind))
        * p.contracts * 100
        for p in book
    )
    assert value_book(book, SPOTS, VOLS, cfg=CFG) == pytest.approx(manual, rel=1e-12)


def test_scenarios_match_single_valuation(book):
    """Vectorised scenario valuation equals one-at-a-time valuation."""
    scen_s = pd.DataFrame([SPOTS * 0.9, SPOTS, SPOTS * 1.1])
    scen_v = pd.DataFrame([VOLS + 0.05, VOLS, VOLS - 0.05])
    vec = value_book(book, scen_s, scen_v, days_elapsed=1, cfg=CFG)
    one = [value_book(book, scen_s.iloc[i], scen_v.iloc[i], days_elapsed=1, cfg=CFG)
           for i in range(3)]
    np.testing.assert_allclose(vec, one, rtol=1e-12)


def test_expired_book_is_intrinsic(book):
    v = position_values(book, SPOTS * 1.2, VOLS, days_elapsed=63, cfg=CFG)[0]
    intrinsic = [
        (max(1.2 * SPOTS[p.underlying] - p.strike, 0) if p.kind == "call"
         else max(p.strike - 1.2 * SPOTS[p.underlying], 0)) * p.contracts * 100
        for p in book
    ]
    np.testing.assert_allclose(v, intrinsic, atol=1e-9)


def test_dollar_delta_matches_bump(book):
    """$ delta / S = change in book value per $1 spot move (finite difference)."""
    g = book_greeks(book, SPOTS, VOLS, cfg=CFG)
    for u in SPOTS.index:
        h = 1e-4 * SPOTS[u]
        up, dn = SPOTS.copy(), SPOTS.copy()
        up[u] += h
        dn[u] -= h
        fd = (value_book(book, up, VOLS, cfg=CFG) - value_book(book, dn, VOLS, cfg=CFG)) / (2 * h)
        assert g.loc[u, "dollar_delta"] / SPOTS[u] == pytest.approx(fd, rel=1e-6)
