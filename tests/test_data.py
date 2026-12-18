"""Unit tests for the data transformations (not the downloaded data itself).

These use a small hand-built price frame so the formulas can be checked
exactly. They are tests of the code, not a substitute for real data.
"""

import numpy as np
import pandas as pd
import pytest

from risk_engine.config import load_config
from risk_engine.data import build_market_data


def _prices(n: int = 60) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=n)
    # Deterministic alternating moves so realised vol is known and non-zero.
    up_down = np.where(np.arange(n) % 2 == 0, 1.02, 0.99)
    return pd.DataFrame(
        {"A": 100 * np.cumprod(up_down), "B": 50 * np.cumprod(up_down[::-1])},
        index=idx,
    )


@pytest.fixture
def cfg():
    c = load_config()
    c["data"]["min_rows"] = 10
    return c


def test_shapes_and_no_nans(cfg):
    md = build_market_data(_prices(), cfg)
    w = cfg["volatility"]["window"]
    # Lose 1 row for the first return, w-1 more for the vol window, 1 for vol change.
    assert len(md.prices) == 60 - (w + 1)
    for df in (md.prices, md.returns, md.vols, md.vol_changes):
        assert not df.isna().any().any()
        assert df.index.equals(md.prices.index)


def test_log_return_and_vol_formula(cfg):
    p = _prices()
    md = build_market_data(p, cfg)
    t = md.prices.index[-1]
    r = np.log(p / p.shift(1))
    assert md.returns.loc[t, "A"] == pytest.approx(np.log(p["A"].iloc[-1] / p["A"].iloc[-2]))
    expected_vol = r["A"].iloc[-30:].std() * np.sqrt(252)
    assert md.vols.loc[t, "A"] == pytest.approx(max(expected_vol, 0.10))


def test_vol_floor(cfg):
    idx = pd.bdate_range("2024-01-01", periods=60)
    flat = pd.DataFrame({"A": 100 * 1.0001 ** np.arange(60)}, index=idx)  # ~zero vol
    md = build_market_data(flat, cfg)
    assert (md.vols["A"] == cfg["volatility"]["vol_floor"]).all()


def test_misaligned_dates_dropped(cfg):
    p = _prices()
    p.iloc[40, 1] = np.nan  # ticker B missing one day
    md = build_market_data(p, cfg)
    assert p.index[40] not in md.prices.index


def test_too_few_rows_fails(cfg):
    cfg["data"]["min_rows"] = 1000
    with pytest.raises(AssertionError):
        build_market_data(_prices(), cfg)
