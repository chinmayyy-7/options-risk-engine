"""Tests for the stress grid and the Taylor approximation."""

import numpy as np
import pandas as pd
import pytest

from risk_engine.book import build_book
from risk_engine.config import load_config
from risk_engine.stress import named_scenarios, pivot, shocked_pnl, stress_grid, worst_stress_loss

CFG = load_config()
SPOTS = pd.Series({"SPY": 500.0, "AAPL": 200.0, "NVDA": 100.0})
VOLS = pd.Series({"SPY": 0.15, "AAPL": 0.25, "NVDA": 0.50})
BOOK = build_book(SPOTS, pd.Timestamp("2025-01-02"), CFG)


@pytest.fixture(scope="module")
def grid():
    return stress_grid(BOOK, SPOTS, VOLS, 0, CFG)


def test_zero_shock_zero_pnl(grid):
    cell = grid[(grid.spot_shock == 0) & (grid.vol_shift == 0)]
    assert len(cell) == 1
    for col in ("total", "SPY", "AAPL", "NVDA", "taylor"):
        assert cell[col].iloc[0] == pytest.approx(0.0, abs=1e-8)


def test_grid_has_35_symmetric_cells(grid):
    assert len(grid) == 35
    p = pivot(grid, "total")
    assert p.shape == (7, 5)
    spot, vol = np.array(p.index), np.array(p.columns)
    np.testing.assert_allclose(spot, -spot[::-1])   # shocks symmetric around 0
    np.testing.assert_allclose(vol, -vol[::-1])
    assert not grid.duplicated(["spot_shock", "vol_shift"]).any()


def test_underlyings_sum_to_total(grid):
    np.testing.assert_allclose(grid[["SPY", "AAPL", "NVDA"]].sum(axis=1), grid["total"], rtol=1e-12)


def test_short_gamma_vega_shape(grid):
    """Short gamma: big moves either way lose. Short vega: higher vol loses."""
    p = pivot(grid, "total")
    assert p.loc[-0.20, 0.0] < 0 and p.loc[0.20, 0.0] < 0
    assert (np.diff(p.to_numpy(), axis=1) < 0).all()  # P&L falls as vol rises in every row


def test_named_scenarios_match_grid(grid):
    named = named_scenarios(BOOK, SPOTS, VOLS, 0, CFG)
    p = pivot(grid, "total")
    assert named["Crash"] == pytest.approx(p.loc[-0.20, 0.10])
    assert named["Squeeze"] == pytest.approx(p.loc[0.10, 0.05])
    assert named["Vol crush"] == pytest.approx(p.loc[0.0, -0.10])
    assert worst_stress_loss(BOOK, SPOTS, VOLS, 0, CFG) == pytest.approx(-grid["total"].min())


def test_taylor_accurate_for_small_shocks():
    """For tiny moves the delta-gamma-vega expansion should match full revaluation."""
    cfg = {**CFG, "stress": {**CFG["stress"], "spot_shocks": [0.001], "vol_shifts": [0.001]}}
    g = stress_grid(BOOK, SPOTS, VOLS, 0, cfg)
    assert abs(g["taylor_error"].iloc[0]) < 0.01 * abs(g["total"].iloc[0])


def test_vol_floor_applied():
    low = VOLS * 0 + 0.08   # 8% vol, shifted -10 pts would be negative without the floor
    shocks = pd.DataFrame({"spot_shock": [0.0, 0.0], "vol_shift": [-0.10, -0.03]})
    pnl = shocked_pnl(BOOK, SPOTS, low, 0, shocks, CFG)
    assert pnl[0] == pytest.approx(pnl[1])   # both floored at 5%
